"""Behavioral checks of load incentives, unserved clients and old snapshots."""
import unittest
from unittest.mock import patch
import config
from training_method.Load_balance import load_balance_score
from training_method.Network_reward import calculate_reward


def rows(loads, unassociated=0, satisfaction=.5):
    result = [dict(ap=i, demand_mbps=100., satisfaction_ratio=satisfaction)
              for i, count in enumerate(loads) for _ in range(count)]
    return result + [dict(ap=-1, demand_mbps=100., satisfaction_ratio=0.) for _ in range(unassociated)]


class LoadBalanceTests(unittest.TestCase):
    def setUp(self):
        # Isolate fourth-objective tests; fifth-objective behavior has its own
        # tests with actual RU/SINR allocations rather than synthetic load rows.
        patcher = patch.multiple(config, SINR_MARGIN_REWARD_WEIGHT=0., SINR_LOSS_REWARD_WEIGHT=0.,
                                 CONNECTIVITY_REWARD_WEIGHT=0.,
                                 LOAD_BALANCE_OVERLOAD_STRENGTH=None, LOAD_BALANCE_MODE='client_count',
                                 LOAD_BALANCE_REWARD_WEIGHT=.15, THROUGHPUT_REWARD_WEIGHT=.45)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_balanced_and_overloaded_and_unserved(self):
        self.assertEqual(load_balance_score(rows([2]*5)), 1.)
        self.assertEqual(load_balance_score(rows([2,5,1,1,1])), .7)
        self.assertEqual(load_balance_score(rows([2,4,2,1,1])), .8)
        self.assertEqual(load_balance_score(rows([1]*5, 5)), .5)
        self.assertEqual(load_balance_score(rows([], 10)), 0.)

    def test_zero_demand_does_not_change_load_or_denominator(self):
        base=rows([3], 1)
        self.assertEqual(load_balance_score(base), .5)
        self.assertEqual(load_balance_score(base+[dict(ap=1,demand_mbps=0.)]), .5)
        self.assertEqual(load_balance_score([]), 0.)

    def test_configurable_cap_and_invalid_inputs(self):
        self.assertEqual(load_balance_score(rows([3], 1), 3), .75)
        for cap in [0,-1,1.5,True]:
            with self.assertRaises(ValueError):load_balance_score([],cap)
        with self.assertRaises(ValueError):load_balance_score([dict(ap=-2,demand_mbps=100)])

    def test_reward_uses_signed_load_delta_at_exact_weight(self):
        before,after=rows([2,5,1,1,1]),rows([2,4,2,1,1])
        settings=config.reward_settings()
        reward,parts=calculate_reward(.5,.5,after,False,before,settings)
        self.assertAlmostEqual(parts['load_balance_score'], .8)
        self.assertAlmostEqual(parts['load_balance'], .1)
        self.assertAlmostEqual(reward,.15*.1)
        reverse,_=calculate_reward(.5,.5,before,False,after,settings)
        self.assertAlmostEqual(reverse,-reward)

    def test_same_load_does_not_repeat_bonus_and_gains_telescope(self):
        state=rows([2,2,2,2,2]);reward,_=calculate_reward(.5,.5,state,False,state)
        self.assertEqual(reward,0.)
        states=[rows([],10),rows([10]),rows([2,8]),rows([2,2,6]),rows([2,2,2,4]),rows([2]*5)]
        settings=dict(config.reward_settings(),COVERAGE_REWARD_WEIGHT=0.,THROUGHPUT_REWARD_WEIGHT=0.,CONNECTIVITY_REWARD_WEIGHT=0.)
        total=sum(calculate_reward(.5,.5,b,False,a,settings)[0] for a,b in zip(states,states[1:]))
        self.assertAlmostEqual(total,.15)

    def test_old_snapshot_keeps_three_objective_reward(self):
        old=dict(COVERAGE_REWARD_WEIGHT=.2,THROUGHPUT_REWARD_WEIGHT=.7,CONNECTIVITY_REWARD_WEIGHT=.1,
                 COVERAGE_GAIN_SCALE=1.,THROUGHPUT_GAIN_SCALE=1.)
        settings=config.reward_settings(old)
        self.assertEqual(settings['LOAD_BALANCE_REWARD_WEIGHT'],0.)
        reward,_=calculate_reward(.8,.1,[dict(satisfaction_ratio=.9)],True,[dict(satisfaction_ratio=.2)],settings)
        self.assertAlmostEqual(reward,.2*.7+.7*.7+.1)

    def test_zero_weight_ablation_still_reports_load(self):
        settings=dict(config.reward_settings(),LOAD_BALANCE_REWARD_WEIGHT=0.)
        reward,parts=calculate_reward(.5,.5,rows([2,4,2,1,1]),False,rows([2,5,1,1,1]),settings)
        self.assertAlmostEqual(parts['load_balance_score'],.8)
        self.assertAlmostEqual(parts['load_balance'],.1)
        self.assertEqual(reward,0.)

    def test_requested_three_client_scores_and_multi_ap_overload_accumulation(self):
        for strength, expected in ((0., 1.), (1., .8), (1.5, .7), (2., .6)):
            self.assertAlmostEqual(load_balance_score(rows([3]), 2, strength), expected)
            self.assertAlmostEqual(load_balance_score(rows([3,2,2,2,1]), 2, strength), expected)
        for loads in ([4,2,2,1,1], [3,3,2,1,1]):
            self.assertAlmostEqual(load_balance_score(rows(loads), 2, 1.), .6)
            self.assertAlmostEqual(load_balance_score(rows(loads), 2, 2.), .2)
        self.assertEqual(load_balance_score(rows([10]), 2, 1.), 0.)
        self.assertEqual(load_balance_score(rows([2]*5), 2, 2.), 1.)

    def test_new_formula_unassociated_zero_demand_and_custom_cap(self):
        self.assertAlmostEqual(load_balance_score(rows([3],1), 2, 1.), .75*.8)
        self.assertEqual(load_balance_score(rows([2],2), 2, 1.), .5)
        self.assertEqual(load_balance_score(rows([],10), 2, 1.), 0.)
        self.assertEqual(load_balance_score([], 2, 1.), 0.)
        self.assertAlmostEqual(load_balance_score(rows([4]), 3, 1.), .8)
        self.assertEqual(load_balance_score(rows([3])+[dict(ap=0,demand_mbps=0.)],2,1.),
                         load_balance_score(rows([3]),2,1.))
        for strength in (-1., True, float('nan'), float('inf'), '2'):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                load_balance_score([],2,strength)

    def test_new_signed_reward_delta_uses_saved_strength_at_existing_weight(self):
        before, after = rows([4,2,2,1,1]), rows([3,2,2,2,1])
        for strength, expected in ((1., .03), (2., .06)):
            settings = dict(config.reward_settings(), LOAD_BALANCE_OVERLOAD_STRENGTH=strength)
            reward, parts = calculate_reward(.5,.5,after,False,before,settings)
            self.assertAlmostEqual(reward, expected)
            self.assertAlmostEqual(parts['load_balance_score'], .8 if strength==1 else .6)
            reverse, _ = calculate_reward(.5,.5,before,False,after,settings)
            self.assertAlmostEqual(reverse, -reward)
            unchanged, _ = calculate_reward(.5,.5,after,False,after,settings)
            self.assertEqual(unchanged, 0.)

    def test_old_snapshot_never_inherits_live_overload_strength(self):
        settings = config.reward_settings()
        settings.pop('LOAD_BALANCE_OVERLOAD_STRENGTH')
        with patch.object(config, 'LOAD_BALANCE_OVERLOAD_STRENGTH', 2.):
            restored = config.reward_settings(settings)
            self.assertIsNone(restored['LOAD_BALANCE_OVERLOAD_STRENGTH'])
            _, parts = calculate_reward(.5,.5,rows([3]),False,rows([],3),restored)
        self.assertAlmostEqual(parts['load_balance_score'], 2/3)

    def test_final_report_and_reward_use_identical_saved_parameters(self):
        from training_method.Prediction_analysis import final_metrics
        from training_method.Sinr_loss import validation_objective
        allocations = rows([3,2,2,2,1])
        for row in allocations:
            row['throughput_mbps'] = 50.
        network = dict(allocation_results=allocations, mesh_connectivity=1., mesh_connected=True,
            network_summary=dict(mean_satisfaction=.5,demand_met_ratio=0.,total_throughput_mbps=500.,associated_clients=10))
        settings = dict(config.reward_settings(),LOAD_BALANCE_OVERLOAD_STRENGTH=2.)
        metrics = final_metrics(.5, network, 2, settings=settings)
        _, parts = calculate_reward(.5,.5,allocations,False,rows([],10),settings)
        self.assertAlmostEqual(metrics['load_balance'], .6)
        self.assertEqual(metrics['load_balance'], parts['load_balance_score'])
        self.assertAlmostEqual(validation_objective(metrics,settings),.2*.5+.45*.5+.15*.6)

    def test_new_reward_gains_still_telescope_to_final_load_score(self):
        states = [rows([],10),rows([10]),rows([2,8]),rows([2,2,6]),rows([2,2,2,4]),rows([2]*5)]
        settings = dict(config.reward_settings(),LOAD_BALANCE_OVERLOAD_STRENGTH=2.,
            COVERAGE_REWARD_WEIGHT=0.,THROUGHPUT_REWARD_WEIGHT=0.,CONNECTIVITY_REWARD_WEIGHT=0.)
        total = sum(calculate_reward(.5,.5,b,False,a,settings)[0] for a,b in zip(states,states[1:]))
        self.assertAlmostEqual(total,.15)


if __name__=='__main__':unittest.main()
