"""Placement damage, re-association, snapshot compatibility and score direction."""
import copy
import unittest
import numpy as np
import config
from config_radio import ChannelConfig
from training_method.Sinr_loss import placement_sinr_loss, loss_parameters, validation_objective
from training_method.Network_reward import calculate_reward
from training_method.Network_environment import run_network_environment
from training_method.Prediction_analysis import ANALYSIS_METRICS, summarize_trials
from training_method.Network_state import build_state


def row(client, sinr=None, ap=0, demand=100.):
    return dict(client=client, ap=ap, sinr_db=sinr, demand_mbps=demand,
                satisfaction_ratio=1., ru_tones=484, time_fraction=1.)


class SinrLossTests(unittest.TestCase):
    def settings(self, **changes):
        return dict(config.reward_settings(), COVERAGE_REWARD_WEIGHT=0., THROUGHPUT_REWARD_WEIGHT=0.,
                    CONNECTIVITY_REWARD_WEIGHT=0., LOAD_BALANCE_REWARD_WEIGHT=0.,
                    SINR_LOSS_REWARD_WEIGHT=.1, **changes)

    def test_all_positive_client_denominator_clipping_disconnect_and_zero_demand(self):
        old=[row(0,25),row(1,25),row(2,25),row(3,None,-1),row(4,50,demand=0)]
        new=[row(0,24),row(1,20),row(2,None,-1),row(3,30),row(4,4,demand=0)]
        before, after=copy.deepcopy(old),copy.deepcopy(new)
        loss=placement_sinr_loss(old,new,self.settings())
        self.assertAlmostEqual(loss['sinr_loss'],(.1+.5+1)/4)
        self.assertEqual(loss['protected_clients'],3)
        self.assertEqual(loss['disconnected_clients'],1)
        self.assertIsNone(loss['clients'][2]['sinr_loss_db'])
        self.assertEqual((old,new),(before,after))

    def test_reassociation_compares_actual_serving_sinr_and_no_gain_offsets_losses(self):
        old=[row(0,25),row(1,25)]
        new=[row(0,29,1),row(1,20,1)]
        self.assertAlmostEqual(placement_sinr_loss(old,new,self.settings())['sinr_loss'],.25)
        self.assertEqual(placement_sinr_loss(old,old,self.settings())['sinr_loss'],0.)
        self.assertEqual(placement_sinr_loss([],new,self.settings())['sinr_loss'],0.)
        self.assertEqual(placement_sinr_loss([],[],self.settings())['sinr_loss'],0.)

    def test_first_ap_and_zero_demand_cost_zero_and_client_ids_allow_reordering(self):
        old=[row(0,None,-1),row(1,None,-1)]
        new=[row(1,20),row(0,25)]
        self.assertEqual(placement_sinr_loss(old,new,self.settings())['sinr_loss'],0.)
        self.assertEqual(placement_sinr_loss([row(0,30,demand=0)],[row(0,None,-1,demand=0)],self.settings())['sinr_loss'],0.)
        self.assertAlmostEqual(placement_sinr_loss(new,[row(0,15),row(1,25)],self.settings())['sinr_loss'],.5)

    def test_direct_step_cost_not_delta_and_zero_weight_still_reports_actual_loss(self):
        old,mid,new=[row(0,30)],[row(0,25)],[row(0,20)]
        settings=self.settings()
        for earlier,later in ((old,mid),(mid,new)):
            reward,parts=calculate_reward(.5,.5,later,False,earlier,settings)
            self.assertAlmostEqual(parts['sinr_loss'],.5)
            self.assertAlmostEqual(reward,-.05)
            self.assertEqual(parts['sinr_loss_reward'],reward)
        reward,parts=calculate_reward(.5,.5,new,False,mid,
            dict(settings,SINR_LOSS_REWARD_WEIGHT=0.))
        self.assertEqual(reward,0.)
        self.assertEqual(parts['sinr_loss'],.5)
        self.assertEqual(placement_sinr_loss([row(0,60)],[row(0,4)],settings)['sinr_loss'],1.)

    def test_old_snapshot_retains_margin_and_never_inherits_new_penalty(self):
        old=dict(COVERAGE_REWARD_WEIGHT=.2,THROUGHPUT_REWARD_WEIGHT=.45,CONNECTIVITY_REWARD_WEIGHT=.1,
                 LOAD_BALANCE_REWARD_WEIGHT=.15,SINR_MARGIN_REWARD_WEIGHT=.1,
                 COVERAGE_GAIN_SCALE=1.,THROUGHPUT_GAIN_SCALE=1.)
        settings=config.reward_settings(old)
        self.assertEqual(settings['SINR_LOSS_REWARD_WEIGHT'],0.)
        self.assertEqual(settings['SINR_MARGIN_REWARD_WEIGHT'],.1)
        settings.update(COVERAGE_REWARD_WEIGHT=0.,THROUGHPUT_REWARD_WEIGHT=0.,CONNECTIVITY_REWARD_WEIGHT=0.,LOAD_BALANCE_REWARD_WEIGHT=0.)
        reward,_=calculate_reward(.5,.5,[row(0,23)],False,[row(0,26)],settings)
        self.assertAlmostEqual(reward,-.02)

    def test_invalid_settings_and_malformed_protected_measurements_fail(self):
        for key,values in (('SINR_LOSS_SCALE_DB',(0.,-1.,float('nan'),float('inf'))),
                           ('SINR_LOSS_REWARD_WEIGHT',(-1.,float('nan'),float('inf')))):
            for value in values:
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                    loss_parameters(dict(self.settings(),**{key:value}))
        with self.assertRaises(ValueError):loss_parameters(dict(self.settings(),SINR_MARGIN_REWARD_WEIGHT=.1))
        for old,new in (([row(0,None)],[row(0,20)]),([row(0,20)],[row(0,float('nan'))]),
                        ([row(0,20)],[row(1,20)]),([row(0,20)],[row(0,20,demand=50)])):
            with self.assertRaises(ValueError):placement_sinr_loss(old,new,self.settings())

    def test_real_environment_recomputes_interference_before_scoring(self):
        cfg=ChannelConfig(mesh_snr_threshold_db=4., client_sinr_threshold_db=4.);clients=[(3,2)];aps=[(0,0),(1,0)]
        signals=[np.full((4,5),-40.),np.full((4,5),-45.)]
        old=run_network_environment(aps[:1],clients,[100.],signals[:1],cfg)
        new=run_network_environment(aps,clients,[100.],signals,cfg)
        self.assertTrue(old['allocation_results'][0]['demand_met'])
        self.assertFalse(new['allocation_results'][0]['demand_met'])
        self.assertEqual(new['connected_AP'],[0])
        reward,parts=calculate_reward(0.,0.,new['allocation_results'],True,
            old['allocation_results'],self.settings(),channel_cfg=cfg)
        self.assertEqual(parts['sinr_loss'],1.)
        self.assertAlmostEqual(reward,-.1)

    def test_validation_uses_trajectory_sum_and_cost_comparison_is_lower_better(self):
        metrics=dict(coverage=.8,mean_satisfaction=.8,mesh_connectivity=1.,load_balance=.8,
                     sinr_margin=1.,sinr_loss_sum=1.2)
        settings=dict(config.reward_settings(), SINR_LOSS_REWARD_WEIGHT=.1, CONNECTIVITY_REWARD_WEIGHT=0.)
        self.assertAlmostEqual(validation_objective(metrics,settings),.2*.8+.5*.8+.2*.8-.1*1.2)
        with self.assertRaises(ValueError):validation_objective(dict(metrics,sinr_loss_sum=None),settings)
        trials=[dict(gnn_cnn={'metrics':{key:(.2 if key=='sinr_loss_sum' else .8) for key,_,_ in ANALYSIS_METRICS}},
                     random={'metrics':{key:(.5 if key=='sinr_loss_sum' else .7) for key,_,_ in ANALYSIS_METRICS}})]
        summary=summarize_trials(trials,100)
        self.assertEqual(summary['paired_difference_gnn_minus_random']['sinr_loss_sum']['win_rate'],1.)
        self.assertAlmostEqual(summary['paired_difference_gnn_minus_random']['sinr_loss_sum']['mean'],-.3)

    def test_replacing_objective_leaves_all_state_inputs_identical(self):
        cfg=ChannelConfig();walls=np.zeros((4,5));clients=[(3,2)];aps=[(0,0),(1,0)]
        signals=[np.full(walls.shape,-40.),np.full(walls.shape,-45.)]
        net=run_network_environment(aps,clients,[100.],signals,cfg)
        current=dict(config.snapshot(),MAX_NODES=8)
        legacy=dict(current,SINR_MARGIN_REWARD_WEIGHT=.1,SINR_LOSS_REWARD_WEIGHT=0.)
        def state(settings):
            return build_state(walls,walls,aps,clients,[100.],signals[0],net,2,5,8,
                feature_settings=settings,grid_size_meters=.1,channel_cfg=cfg,mac_efficiency=.7)
        a,b=state(current),state(legacy)
        for key in ('map','nodes','adjacency','mask'):
            np.testing.assert_array_equal(a[key],b[key])


if __name__=='__main__':unittest.main()
