"""Resource load reward behavior and exact historical objective replay."""
import json
from pathlib import Path
import unittest
import config
from training_method.Load_balance import resource_load_score, load_balance_from_settings
from training_method.Network_reward import calculate_reward
from training_method.Prediction_analysis import final_metrics
from training_method.Mesh_constraint import connectivity_reward_mode


def rows(loads, capacity=250., unassociated=0):
    result=[dict(ap=i,demand_mbps=100.,access_capacity_mbps=capacity,
                 throughput_mbps=50.,satisfaction_ratio=.5)
            for i,count in enumerate(loads) for _ in range(count)]
    return result+[dict(ap=-1,demand_mbps=100.,access_capacity_mbps=0.,
                        throughput_mbps=0.,satisfaction_ratio=0.) for _ in range(unassociated)]


class ResourceLoadTests(unittest.TestCase):
    def test_overload_only_and_accumulation(self):
        self.assertEqual(resource_load_score(rows([2]*5)),1.)
        self.assertAlmostEqual(resource_load_score(rows([3,3,2,1,1])),1.-.4*(1.2-1)*2)
        self.assertAlmostEqual(resource_load_score(rows([5])),.6)
        self.assertEqual(resource_load_score(rows([10],capacity=100.)),0.)

    def test_same_people_different_capacity_changes_score(self):
        self.assertEqual(resource_load_score(rows([3],capacity=400.)),1.)
        self.assertAlmostEqual(resource_load_score(rows([3],capacity=200.)),.8)
        self.assertAlmostEqual(resource_load_score(rows([3],capacity=100.)),.2)
        # Actual/demand-capped throughput is not the load denominator.
        actual=rows([3],capacity=200.)
        for row in actual:row['throughput_mbps']=1.
        self.assertAlmostEqual(resource_load_score(actual),.8)

    def test_unserved_zero_demand_zero_capacity_and_disabled_penalty(self):
        self.assertEqual(resource_load_score(rows([2],unassociated=2)),.5)
        self.assertEqual(resource_load_score(rows([],unassociated=10)),0.)
        self.assertEqual(resource_load_score([]),0.)
        base=rows([2]);self.assertEqual(resource_load_score(base+[dict(ap=0,demand_mbps=0.)]),1.)
        self.assertEqual(resource_load_score(rows([1],capacity=0.)),0.)
        self.assertEqual(resource_load_score(rows([1],capacity=0.),kappa=0.),1.)

    def test_mixed_demands_and_parameter_validation(self):
        mixed=[dict(ap=0,demand_mbps=50.,access_capacity_mbps=100.),
               dict(ap=0,demand_mbps=100.,access_capacity_mbps=200.)]
        self.assertEqual(resource_load_score(mixed),1.)
        self.assertAlmostEqual(resource_load_score(mixed,threshold=.5),.8)
        for k in [-1,True,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):resource_load_score([],kappa=k)
        for threshold in [0,-1,True,float('inf')]:
            with self.assertRaises(ValueError):resource_load_score([],threshold=threshold)
        for capacity in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):resource_load_score(rows([1],capacity=capacity))

    def test_current_reward_reports_and_signed_delta_agree(self):
        settings=dict(config.reward_settings(),COVERAGE_REWARD_WEIGHT=0.,
                      THROUGHPUT_REWARD_WEIGHT=0.,CONNECTIVITY_REWARD_WEIGHT=0.,
                      LOAD_BALANCE_REWARD_WEIGHT=.2,SINR_LOSS_REWARD_WEIGHT=0.,SINR_MARGIN_REWARD_WEIGHT=0.)
        before,after=rows([3,3,2,1,1]),rows([2]*5)
        reward,parts=calculate_reward(.5,.5,after,False,before,settings)
        self.assertAlmostEqual(reward,.2*(1-resource_load_score(before)))
        reverse,_=calculate_reward(.5,.5,before,False,after,settings)
        self.assertAlmostEqual(reverse,-reward)
        net=dict(allocation_results=after,mesh_connectivity=1.,mesh_connected=True,
            network_summary=dict(mean_satisfaction=.5,demand_met_ratio=0.,total_throughput_mbps=500.,associated_clients=10))
        self.assertEqual(final_metrics(.5,net,settings=settings)['load_balance'],parts['load_balance_score'])
        self.assertEqual(connectivity_reward_mode(settings),'largest_component_ratio_gain')

    def test_saved_count_snapshots_never_adopt_new_load_mode(self):
        root=Path(__file__).resolve().parents[1]
        folders=sorted((root/'model').glob('AP_MESH_OFDMA_2026120[345]*'))
        checked=0
        for folder in folders:
            if not (folder/'best_validation_trials.json').exists():continue
            c=json.loads((folder/'config.json').read_text(encoding='utf-8-sig'))
            if 'LOAD_BALANCE_MODE' in c['training']:continue
            settings=config.reward_settings(c['training'])
            self.assertEqual(settings['LOAD_BALANCE_MODE'],'client_count')
            trials=json.loads((folder/'best_validation_trials.json').read_text(encoding='utf-8-sig'))
            for trial in trials:
                self.assertAlmostEqual(load_balance_from_settings(trial['allocation_results'],settings),
                                       trial['metrics']['load_balance'])
                checked+=1
        self.assertGreaterEqual(checked,240)


if __name__=='__main__':unittest.main()
