"""Node-scale geometry/link reasoning; no grid-by-node attention tensor."""
import tensorflow as tf
from tensorflow.keras import layers
from training_method.Link_relation_features import CORE_NODE_FEATURES, RELATION_FEATURES


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class NodeCore(layers.Layer):
    def __init__(self, width=CORE_NODE_FEATURES, **kwargs):
        super().__init__(**kwargs)
        self.width = int(width)

    def call(self, nodes):
        return nodes[..., :self.width]

    def get_config(self):
        return dict(super().get_config(), width=self.width)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class ExactNodeSample(layers.Layer):
    def call(self, inputs):
        features, nodes, mask = inputs
        shape = tf.shape(features)
        xy = tf.clip_by_value(nodes[..., 2:4], 0., 1.)
        xs = tf.cast(tf.round(xy[..., 0]*tf.cast(shape[2]-1, xy.dtype)), tf.int32)
        ys = tf.cast(tf.round(xy[..., 1]*tf.cast(shape[1]-1, xy.dtype)), tf.int32)
        batches = tf.broadcast_to(tf.range(shape[0])[:, None], tf.shape(xs))
        return tf.gather_nd(features, tf.stack([batches, ys, xs], axis=-1))*mask[..., None]

    def compute_output_shape(self, shapes):
        return (shapes[1][0], shapes[1][1], shapes[0][-1])


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class NodeRelations(layers.Layer):
    def __init__(self, slots=0, client_neighbors=3, core_width=CORE_NODE_FEATURES, ap_geometry=False,
                 relation_features=RELATION_FEATURES, **kwargs):
        super().__init__(**kwargs)
        self.slots, self.client_neighbors = int(slots), int(client_neighbors)
        self.core_width, self.ap_geometry = int(core_width), bool(ap_geometry)
        self.relation_features = int(relation_features)

    def call(self, inputs):
        core, packed, adjacency, mask = inputs
        shape = tf.shape(core);batch,count = shape[0],shape[1]
        if self.slots:
            tf.debugging.assert_less_equal(count, self.slots, message='Node count exceeds saved relation slots')
            physical = tf.reshape(packed[..., self.core_width:],
                                  [batch,count,self.slots,self.relation_features])[:, :, :count]
        else:
            physical = tf.zeros([batch,count,count,self.relation_features], core.dtype)
        xy = core[..., 33:35] if self.ap_geometry else core[..., 2:4]
        relative = xy[:, None, :, :] - xy[:, :, None, :]
        distance2 = tf.reduce_sum(tf.square(relative), axis=-1)
        real = (mask[:, :, None]>0)&(mask[:, None, :]>0)
        clients = core[..., 1]>.5;aps = core[..., 0]>.5
        cross = (clients[:, :, None]&aps[:, None, :])|(aps[:, :, None]&clients[:, None, :])
        known = physical[..., 0]>.5
        physical = physical*tf.cast(real&cross&known, core.dtype)[..., None]
        # Geometric client edges describe demand clusters, not wireless links.
        cc = clients[:, :, None]&clients[:, None, :]&real&~tf.eye(count,dtype=tf.bool)[None]
        distances = tf.sort(tf.where(cc,distance2,tf.cast(1e9,core.dtype)),axis=-1)
        cutoff = tf.gather(distances,tf.minimum(count,self.client_neighbors)-1,axis=-1)
        near = cc&(distance2<=cutoff[..., None])  # include cutoff ties, independent of node order
        near = near|tf.transpose(near,[0,2,1])
        observed = adjacency>0
        connected = real&(observed|(cross&known)|near)
        if self.ap_geometry:
            connected |= real & aps[:, :, None] & aps[:, None, :]
        kinds_i = tf.broadcast_to(core[:, :, None, :2],[batch,count,count,2])
        kinds_j = tf.broadcast_to(core[:, None, :, :2],[batch,count,count,2])
        features = tf.concat([physical,relative,tf.sqrt(distance2[..., None]+1e-12),
                              kinds_i,kinds_j,adjacency[..., None]],axis=-1)
        features *= tf.cast(connected,core.dtype)[..., None]
        return features,tf.cast(connected,core.dtype)

    def get_config(self):
        return dict(super().get_config(),slots=self.slots,client_neighbors=self.client_neighbors,
                    core_width=self.core_width,ap_geometry=self.ap_geometry,
                    relation_features=self.relation_features)


@tf.keras.utils.register_keras_serializable(package='APPlacement')
class ResidualLinkMessage(layers.Layer):
    def __init__(self, width=32, **kwargs):
        super().__init__(**kwargs);self.width=int(width)
        self.message_hidden=layers.Dense(self.width,activation='relu')
        self.message_output=layers.Dense(self.width)
        self.update_projection=layers.Dense(self.width,activation='relu')
        self.normalization=layers.LayerNormalization(epsilon=1e-5)

    def call(self, inputs):
        h,relations,connected,mask=inputs
        shape=tf.shape(h);pairshape=[shape[0],shape[1],shape[1],self.width]
        own=tf.broadcast_to(h[:, :, None, :],pairshape)
        other=tf.broadcast_to(h[:, None, :, :],pairshape)
        messages=self.message_output(self.message_hidden(tf.concat([own,other,relations],axis=-1)))
        aggregate=tf.math.divide_no_nan(tf.reduce_sum(messages*connected[..., None],axis=2),
                                        tf.reduce_sum(connected,axis=2,keepdims=True))
        update=self.update_projection(tf.concat([h,aggregate],axis=-1))
        return self.normalization(h+update)*mask[..., None]

    def get_config(self):
        return dict(super().get_config(),width=self.width)
