"""Independent model: relation semantics, statistics, gradient and checkpoint tests."""
import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import config
from networks.factory import build_network
from networks.catalog import model_spec
from networks.gnn_cnn_relation_aggregation.layers import RelationStatistics,CountSumMax
from training_method.Network_policy import build_policy_model,masked_log_probabilities
from test_shared_compact_inputs import fixture

MODULE='networks.gnn_cnn_relation_aggregation.network'


class RelationAggregationTests(unittest.TestCase):
    def tearDown(self):tf.keras.backend.clear_session()

    def test_count_sum_max_distinguishes_duplicate_neighbors_and_empty_negative_max(self):
        pool=CountSumMax()
        for n in (2,4):
            actual=pool([tf.ones((1,1,n,1)),tf.ones((1,1,n,1))]).numpy()
            np.testing.assert_allclose(actual,[[[n,n,1]]])
        actual=pool([tf.constant([[[[-2.],[-3.],[999.]]]]),tf.constant([[[[1.,0.],[1.,0.],[0.,0.]]]])]).numpy()
        np.testing.assert_allclose(actual,[[[2.,-5.,-2.,0.,0.,0.]]])

    def test_relation_roles_include_failed_links_and_exclude_desired_interference_padding(self):
        core=np.zeros((1,5,36),np.float32);core[0,:2,0]=1;core[0,2:4,1]=1
        core[0,2:4,7]=.5;core[0,2:4,14]=1
        core[0,2,10]=1 # served but unmet
        rel=np.zeros((1,5,5,18),np.float32)
        for a in (0,1):
            for u in (2,3):
                row=np.zeros(18);row[0]=1;row[7]=1
                row[6]=float(a==0);row[5]=float(a==0 and u==2)
                row[8]=.6 if a==1 else 0;row[9]=.7 if a==1 else 0
                rel[0,a,u]=rel[0,u,a]=row
        # Poison padded observations: never count them.
        rel[0,4,:,:]=99;rel[0,:,4,:]=99
        groups,raw=RelationStatistics()([core,rel,np.ones((1,5,5)),np.array([[1,1,1,1,0]],np.float32)])
        groups=groups.numpy();raw=raw.numpy()
        self.assertEqual(groups[0,0,2,0],1) # service
        self.assertEqual(groups[0,0,2,1],0) # desired AP is not interference
        self.assertEqual(groups[0,1,2,1],1)
        self.assertEqual(groups[0,1,3,1],1) # unassociated reference still usable
        self.assertEqual(groups[0,0,3,2],1) # below-threshold/eligible=0 retained
        self.assertEqual(groups[0,0,2,2],1) # unmet overlaps service
        self.assertEqual(groups[0,0,1,3],1) # AP geometry
        self.assertEqual(groups[0,2,3,4],1) # client geometry
        self.assertEqual(float(groups[:,:,4].sum()+groups[:,4].sum()),0)
        self.assertEqual(raw[0,1,2,8],np.float32(.6))

    def test_actor_uses_pair_features_map_and_adjacency_and_has_finite_ppo_gradients(self):
        tf.keras.utils.set_random_seed(71)
        x,saved=fixture(MODULE);model=build_network(snapshot=saved)
        baseline=model(x,training=False)
        self.assertEqual(tuple(baseline[0].shape),(1,9,11,1))
        self.assertAlmostEqual(float(tf.reduce_sum(baseline[0])),1.,places=5)
        for source in ('map','pair','load','adjacency'):
            changed=[v.copy() for v in x]
            if source=='map':changed[0][0,3:7,2:6,0]+=.7
            elif source=='pair':
                pairs=changed[1][...,36:].reshape(1,8,8,10)
                pairs[0,1,2:4,9]+=.7;pairs[0,2:4,1,9]+=.7
            elif source=='load':changed[1][0,0,21:23]+=.5
            else:changed[2][0,0,1]=changed[2][0,1,0]=0
            actual=model(changed,training=False)
            self.assertGreater(float(np.max(np.abs(actual[0]-baseline[0]))),1e-9,source)
        policy=build_policy_model(model)
        with tf.GradientTape() as tape:
            logits,value=policy(x,training=False)
            logp=masked_log_probabilities(logits,np.ones((1,9,11),bool))
            loss=-logp[0,4,5,0]+tf.reduce_mean(tf.square(value-.4))
        grad=tape.gradient(loss,model.trainable_variables)
        self.assertTrue(all(g is not None and np.all(np.isfinite(tf.convert_to_tensor(g))) for g in grad))
        tf.keras.optimizers.Adam(1e-4).apply_gradients(zip(grad,model.trainable_variables))

    def test_permutation_and_padding_do_not_change_predictions(self):
        x,saved=fixture(MODULE);model=build_network(snapshot=saved);before=model(x,training=False)
        perm=np.array([2,0,3,1,6,4,7,5]);changed=[v.copy() for v in x]
        core=x[1][...,:36][:,perm];pairs=x[1][...,36:].reshape(1,8,8,10)[:,perm][:,:,perm]
        changed[1]=np.concatenate([core,pairs.reshape(1,8,80)],-1)
        changed[2]=x[2][:,perm][:,:,perm];changed[3]=x[3][:,perm]
        for a,b in zip(before,model(changed,training=False)):np.testing.assert_allclose(a,b,atol=2e-6)
        changed=[v.copy() for v in x];changed[1][:,4:]=50;changed[2][:,4:]=50;changed[2][:,:,4:]=50
        for a,b in zip(before,model(changed,training=False)):np.testing.assert_allclose(a,b,atol=2e-6)

    def test_full_save_roundtrip_and_saved_widths_ignore_live_config(self):
        x,saved=fixture(MODULE);model=build_network(snapshot=saved);before=model(x,training=False)
        self.assertEqual(model.model_architecture,'gnn_cnn_typed_count_sum_max_v1')
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/'model.keras');model.save(path)
            loaded=tf.keras.models.load_model(path)
            for a,b in zip(before,loaded(x,training=False)):np.testing.assert_allclose(a,b,atol=1e-6)
            with patch.multiple(config,MODEL_MODULE='networks.cnn_network.network',GNN_LITE_CHANNELS=(11,13,15)):
                rebuilt=build_network(snapshot=saved);rebuilt.load_weights(path)
            for a,b in zip(before,rebuilt(x,training=False)):np.testing.assert_allclose(a,b,atol=1e-6)

    def test_resource_state_and_custom_widths(self):
        from training_method.State_schema import state_spec
        with patch.multiple(config,STATE_FEATURE_VERSION='resource_pressure_v7',MAX_NODES=8,MODEL_MODULE=MODULE,GNN_LITE_CHANNELS=(12,16,20)):
            schema=state_spec();model=build_network()
            x=[np.zeros((1,7,9,schema['cnn_channels']),np.float32),np.zeros((1,8,schema['node_features']),np.float32),np.eye(8,dtype=np.float32)[None],np.zeros((1,8),np.float32)]
            x[1][0,0,0]=1;x[3][0,0]=1
            out=model(x,training=False)
            self.assertTrue(all(np.all(np.isfinite(a)) for a in out))
            self.assertEqual(model_spec(MODULE)['architecture'],'gnn_cnn_typed_count_sum_max_v1_resources_v7')

if __name__=='__main__':unittest.main()
