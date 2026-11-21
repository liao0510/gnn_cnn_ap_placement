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
        patcher = patch.object(config, 'SINR_MARGIN_REWARD_WEIGHT', 0.)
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


if __name__=='__main__':unittest.main()
