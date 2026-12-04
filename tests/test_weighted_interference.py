"""Weighted RF equations, exact full-graph masks, feature and legacy consistency."""
import unittest,copy,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import config,config_radio as radio
from config_radio import ChannelConfig
from method.Cal_SNR import calculate_noise_dbm,build_ap_mesh,inspect_client_links
from training_method.Mesh_constraint import MeshPlacementConstraint
from training_method.Network_environment import run_network_environment
from training_method.Network_state import build_state
from training_method.AP_context_features import ap_interference_harm


class WeightedInterferenceTests(unittest.TestCase):
    def test_weak_mesh_interference_is_not_lifted_to_display_floor(self):
        cfg=ChannelConfig(mesh_snr_threshold_db=4,mesh_interference_weight=.05)
        # Real reported fragile prefix: AP2 -> AP0 barely passes 4 dB.
        # A weak AP3 must not become an invented -100 dBm interferer.
        received=np.array([[-20,-83.339996,-83.379997,-120],
                           [-83.339996,-20,-177.62,-83.339996],
                           [-83.379997,-177.62,-20,-150],
                           [-120,-83.339996,-150,-20]],dtype=np.float32)
        aps=[(i,0) for i in range(4)];maps=[row[None] for row in received]
        net=run_network_environment(aps,[],[],maps,cfg)
        edge=next(e for e in net['mesh_edges'] if e['ap_a']==0 and e['ap_b']==2)
        self.assertGreater(edge['sinr_b_to_a_db'],4.)
        self.assertTrue(net['mesh_connected'])
        clipped=build_ap_mesh(aps,[np.clip(m,-100,-20) for m in maps],cfg)
        self.assertFalse(clipped['mesh_connected'])
        from dataclasses import replace
        legacy=replace(cfg,mesh_use_physical_rssi=False)
        self.assertFalse(run_network_environment(aps,[],[],maps,legacy)['mesh_connected'])
        sim=SimpleNamespace(calculate_reverse_signal_map=lambda p:(received[:,p[0]][None],0.))
        constraint=MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY':True,'AP_AMOUNT':4},cfg,(1,4))
        for count in (1,2,3):
            current=run_network_environment(aps[:count],[],[],maps[:count],cfg)
            constraint.record_ap(aps[count-1],maps[count-1],current,sim)
        self.assertTrue(constraint.apply(np.array([[False,False,False,True]]))[0,3])

    def test_defaults_validation_and_legacy_snapshots(self):
        self.assertEqual(radio.channel_config().access_interference_weight,radio.ACCESS_INTERFERENCE_WEIGHT)
        self.assertEqual(radio.channel_config().mesh_interference_weight,radio.MESH_INTERFERENCE_WEIGHT)
        saved=radio.snapshot();saved.pop('ACCESS_INTERFERENCE_WEIGHT');saved.pop('MESH_INTERFERENCE_WEIGHT')
        cfg=radio.channel_config(saved)
        self.assertEqual((cfg.access_interference_weight,cfg.mesh_interference_weight),(1.,0.))
        for value in (-.1,1.1,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):ChannelConfig(mesh_interference_weight=value)
            with self.assertRaises(ValueError):ChannelConfig(access_interference_weight=value)

    def test_access_and_mesh_match_independent_linear_power_formula(self):
        positions=[(i,0) for i in range(5)];noise_maps=[-50,-20,-55,-60,-65]
        maps=[np.full((1,6),p) for p in noise_maps]
        # AP0 -> AP1; receiver AP1 is excluded from interference. Client at x=5
        # also receives AP1: set its power to an effectively absent signal there.
        maps[1][0,5]=-300
        for weight in (0.,.1667,1.):
            cfg=ChannelConfig(mesh_snr_threshold_db=-100,client_sinr_threshold_db=-100,
                access_interference_weight=weight,mesh_interference_weight=weight)
            noise=10**(calculate_noise_dbm(cfg)/10)
            interference=sum(10**(p/10) for p in (-55,-60,-65))
            expected=10*np.log10(10**(-50/10)/(noise+weight*interference))
            net=build_ap_mesh(positions,maps,cfg)
            edge=next(e for e in net['mesh_edges'] if e['ap_a']==0 and e['ap_b']==1)
            self.assertAlmostEqual(edge['sinr_a_to_b_db'],expected,places=10)
            links,_,_=inspect_client_links([(5,0)],positions,maps,[True]*5,cfg)
            self.assertAlmostEqual(links[0]['links'][0]['sinr_db'],expected,places=10)
            self.assertAlmostEqual(links[0]['links'][0]['interference_mw'],weight*interference,places=15)
            self.assertAlmostEqual(edge['snr_a_to_b_db'],-50-calculate_noise_dbm(cfg),places=10)

    def test_independent_weights_and_zero_interference_features(self):
        shape=(3,5);maps=[np.full(shape,-40.),np.full(shape,-60.)]
        cfg=ChannelConfig(mesh_snr_threshold_db=4,client_sinr_threshold_db=4,
                          access_interference_weight=0,mesh_interference_weight=1)
        net=run_network_environment([(0,0),(1,0)],[(4,2)],[100.],maps,cfg)
        row=net['allocation_results'][0]
        self.assertAlmostEqual(row['sinr_db'],-40-calculate_noise_dbm(cfg))
        self.assertEqual(row['interference_mw'],0)
        self.assertTrue(all(h['max_loss_db']==0 for h in ap_interference_harm(net,2,cfg)))
        settings=config.snapshot()
        state=build_state(np.zeros(shape),np.zeros(shape),[(0,0),(1,0)],[(4,2)],[100.],maps[0],net,2,5,
                          feature_settings=settings,channel_cfg=cfg)
        pairs=state['nodes'][:,36:].reshape(64,64,10)
        self.assertEqual(float(np.max(pairs[...,8:10])),0.)
        # Nonzero weight gives exactly the same weighted harm in both inputs.
        cfg=ChannelConfig(mesh_snr_threshold_db=4,client_sinr_threshold_db=4,
                          access_interference_weight=.1667,mesh_interference_weight=0)
        net=run_network_environment([(0,0),(1,0)],[(4,2)],[100.],maps,cfg)
        state=build_state(np.zeros(shape),np.zeros(shape),[(0,0),(1,0)],[(4,2)],[100.],maps[0],net,2,5,
                          feature_settings=settings,channel_cfg=cfg)
        pairs=state['nodes'][:,36:].reshape(64,64,10)
        self.assertAlmostEqual(pairs[1,2,9],state['nodes'][1,24],places=6)

    def _constraint(self, table):
        cfg=ChannelConfig(mesh_snr_threshold_db=4,mesh_interference_weight=.1667)
        constraint=MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY':True,'AP_AMOUNT':3},cfg,(1,len(table)))
        sim=SimpleNamespace(calculate_reverse_signal_map=lambda p:(table[:,p[0]][None],0.))
        for count in (1,2):
            positions=[(i,0) for i in range(count)]
            net=build_ap_mesh(positions,[row[None] for row in table[:count]],cfg)
            constraint.record_ap(positions[-1],table[count-1][None],net,sim)
        return cfg,constraint

    def test_mask_rejects_new_join_that_breaks_old_graph(self):
        table=np.array([[-20,-50,-70,-70],[-50,-20,-35,-48],[-70,-35,-20,-80],[-70,-48,-80,-20]],float)
        cfg,constraint=self._constraint(table)
        available=constraint.apply(np.array([[False,False,True,True]]))
        np.testing.assert_array_equal(available,[[False,False,False,True]])
        for x in (2,3):
            ids=[0,1,x];net=build_ap_mesh([(i,0) for i in ids],[table[i][None] for i in ids],cfg)
            self.assertEqual(available[0,x],net['mesh_connected'])
        # The invalid candidate DOES join AP1; AP0 becomes isolated.
        net=build_ap_mesh([(0,0),(1,0),(2,0)],[r[None] for r in table[:3]],cfg)
        self.assertEqual(net['mesh_adjacency'][1,2],1)
        self.assertFalse(net['mesh_connected'])

    def test_mask_allows_old_edge_loss_when_new_ap_restores_connectivity(self):
        table=np.array([[-20,-50,-35],[-50,-20,-35],[-35,-35,-20]],float)
        cfg,constraint=self._constraint(table)
        self.assertTrue(constraint.apply(np.array([[False,False,True]]))[0,2])
        net=build_ap_mesh([(0,0),(1,0),(2,0)],[r[None] for r in table],cfg)
        self.assertEqual(net['mesh_adjacency'][0,1],0)
        self.assertTrue(net['mesh_connected'])

    def test_mesh_threshold_weight_infeasibility_is_explicit(self):
        with self.assertRaisesRegex(ValueError,'cannot support'):
            MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY':True,'AP_AMOUNT':5},ChannelConfig(mesh_snr_threshold_db=13,mesh_interference_weight=.1667),(3,3))
        MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY':True,'AP_AMOUNT':5},ChannelConfig(mesh_snr_threshold_db=13,mesh_interference_weight=0),(3,3))

    def test_historical_model_replays_original_radio_and_environment(self):
        from training_method.Experiment import validate_model_snapshot
        root=Path(__file__).resolve().parents[1]
        path=root/'model/AP_MESH_OFDMA_20261203_031447_298917_13ef37da/config.json'
        if not path.exists():self.skipTest('Historical real snapshot absent')
        saved=json.loads(path.read_text(encoding='utf-8'))
        validate_model_snapshot(saved,require_selected=False)
        with self.assertRaisesRegex(ValueError,'environment'):validate_model_snapshot(saved)
        cfg=radio.channel_config(saved['radio'])
        self.assertEqual(cfg.mesh_interference_weight,0)
        self.assertEqual(cfg.access_interference_weight,1)

    def test_five_AP_chain_and_exhaustive_material_map_masks_with_production_rays(self):
        from unittest.mock import patch
        import method.Cal_average_gpu as propagation
        with patch.object(propagation,'cp',np):
            cfg=ChannelConfig(mesh_snr_threshold_db=4,client_sinr_threshold_db=4,mesh_interference_weight=.1667)
            walls=np.zeros((1,41))
            sim=propagation.Cal_db_gpu(walls=walls,tx_power=20,frequency_ghz=5.21,grid_size=.1,ray_steps=32,row_chunk=8)
            constraint=MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY':True,'AP_AMOUNT':5},cfg,walls.shape)
            aps=[];maps=[]
            for x in (0,10,20,30,40):
                base=np.ones(walls.shape,bool)
                for old,_ in aps:base[0,old]=False
                self.assertTrue(constraint.apply(base)[0,x])
                aps.append((x,0));maps.append(np.asarray(sim.calculate_signal_map((x,0))[0]))
                net=build_ap_mesh(aps,[np.clip(m,-100,-20) for m in maps],cfg)
                self.assertTrue(net['mesh_connected'])
                constraint.record_ap((x,0),maps[-1],net,sim,prepare_next=x<40)
            self.assertEqual(len(aps),5)
            # Check every free candidate against an actual new forward ray map,
            # including asymmetric integration through mixed material cells.
            walls=np.zeros((5,7));walls[1:4,3]=[1,6,10]
            sim=propagation.Cal_db_gpu(walls=walls,tx_power=20,frequency_ghz=5.21,grid_size=.1,ray_steps=32,row_chunk=2)
            constraint=MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY':True,'AP_AMOUNT':3},cfg,walls.shape)
            aps=[];maps=[]
            for pos in ((0,0),(6,4)):
                aps.append(pos);maps.append(np.asarray(sim.calculate_signal_map(pos)[0]))
                net=build_ap_mesh(aps,[np.clip(m,-100,-20) for m in maps],cfg)
                constraint.record_ap(pos,maps[-1],net,sim)
            base=walls==0
            for x,y in aps:base[y,x]=False
            if np.any(base & constraint.reachable):actual_mask=constraint.apply(base)
            else:actual_mask=base & constraint.reachable
            for y,x in zip(*np.where(base)):
                candidate=np.asarray(sim.calculate_signal_map((int(x),int(y)))[0])
                net=build_ap_mesh(aps+[(int(x),int(y))],[np.clip(m,-100,-20) for m in maps+[candidate]],cfg)
                self.assertEqual(bool(actual_mask[y,x]),net['mesh_connected'],(x,y))

if __name__=='__main__':unittest.main()
