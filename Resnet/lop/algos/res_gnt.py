from torch.nn import Conv2d, Linear, BatchNorm2d
from torch import where, rand, topk, long, empty, zeros, no_grad, tensor
from math import sqrt
import torch
import sys
from torch.nn.init import calculate_gain


def get_layer_bound(layer, init, gain):
    if isinstance(layer, Conv2d):
        return sqrt(1 / (layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]))
    elif isinstance(layer, Linear):
        if init == 'default':
            bound = sqrt(1 / layer.in_features)
        elif init == 'xavier':
            bound = gain * sqrt(6 / (layer.in_features + layer.out_features))
        elif init == 'lecun':
            bound = sqrt(3 / layer.in_features)
        else:
            bound = gain * sqrt(3 / layer.in_features)
        return bound


def get_layer_std(layer, gain):
    if isinstance(layer, Conv2d):
        return gain * sqrt(1 / (layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]))
    elif isinstance(layer, Linear):
        return gain * sqrt(1 / layer.in_features)


class ResGnT(object):
    """
    Generate-and-Test algorithm for a simple resnet, assuming only one fully connected layer at the top and that
    there is no pooling at the end
    """
    def __init__(self, net, hidden_activation, decay_rate=0.99, replacement_rate=1e-4, util_type='weight',
                 maturity_threshold=1000, device=torch.device("cpu")):
        super(ResGnT, self).__init__()

        self.net = net
        self.bn_layers = []
        self.weight_layers = []
        self.get_weight_layers(nn_module=self.net)
        self.num_hidden_layers = len(self.weight_layers) - 1
        self.device = device

        """
        Define the hyper-parameters of the algorithm
        """
        self.replacement_rate = replacement_rate
        self.decay_rate = decay_rate
        self.maturity_threshold = maturity_threshold
        self.hidden_activation = hidden_activation
        self.util_type = util_type

        # Fail loudly on an unrecognised utility function. Historically this class
        # silently accepted any string: the if/elif chain below had no `else`
        # branch, so e.g. the config value "adaptable_contribution" (valid for
        # lop/algos/gnt.py, but NOT implemented here) left self.util as an
        # all-zero tensor forever. `topk(-util[eligible], n)` then resolved the
        # n-way tie by returning the LOWEST n indices, so every replacement hit
        # channels 0..n-1 and ~90% of the network was never touched. Silent
        # fallbacks that disable the algorithm are worse than a crash, so a typo
        # now raises instead of quietly degrading to "order by channel index".
        self.valid_util_types = ('weight', 'contribution', 'adaptable_contribution')
        if self.util_type not in self.valid_util_types:
            raise ValueError(
                "Unknown util_type {0!r} for ResGnT. Valid options: {1}. "
                "Note: 'adaptable_contribution' is implemented here; other GnT "
                "variants ('adaptation', 'zero_contribution', 'random', ...) are "
                "NOT -- see lop/algos/gnt.py for the full GnT family.".format(
                    self.util_type, list(self.valid_util_types))
            )

        """
        Utility of all features/neurons

        mean_feature_mag : decayed running sum of |activation|.
            NOTE: this is an unbounded accumulator (matches upstream gnt.py), so
            it grows like 1/(1-decay_rate) * E|a| and its absolute scale is not
            meaningful -- only the ordering it induces is.
        mean_feature_act : decayed running sum of the signed activation, used with
            Adam-style bias correction to get a genuine EMA of the mean
            activation. Needed by 'adaptable_contribution'.
        """
        self.util, self.ages, self.mean_feature_mag = [], [], []
        self.mean_feature_act = []

        for i in range(self.num_hidden_layers):
            self.util.append(zeros(self.weight_layers[i].out_channels, dtype=torch.float32, device=self.device))
            self.ages.append(zeros(self.weight_layers[i].out_channels, dtype=torch.float32, device=self.device))
            self.mean_feature_mag.append(zeros(self.weight_layers[i].out_channels, dtype=torch.float32, device=self.device))
            self.mean_feature_act.append(zeros(self.weight_layers[i].out_channels, dtype=torch.float32, device=self.device))

        self.accumulated_num_features_to_replace = [0 for i in range(self.num_hidden_layers)]
        self.m = torch.nn.Softmax(dim=1)

        """
        Calculate uniform distribution's bound for random feature initialization
        """
        self.stds = self.compute_std(hidden_activation=hidden_activation)
        """
        Some pre-calculation
        """
        self.num_new_features_to_replace = []
        for i in range(self.num_hidden_layers):
            with no_grad():
                self.num_new_features_to_replace.append(self.replacement_rate * self.weight_layers[i].out_channels)

    def __setstate__(self, state):
        """
        Restore from a pickle written by an older version of this class.

        ResGnT is checkpointed as a whole object (learner_state -> resgnt), so a
        run started before 'adaptable_contribution' existed can be resumed with
        the newer code. Any attribute added after that checkpoint was written is
        lazily re-created here instead of raising AttributeError mid-training.
        """
        self.__dict__.update(state)
        if not hasattr(self, 'mean_feature_act') or self.mean_feature_act is None:
            self.mean_feature_act = [
                zeros(self.weight_layers[i].out_channels, dtype=torch.float32, device=self.device)
                for i in range(self.num_hidden_layers)
            ]
        if not hasattr(self, 'hidden_activation'):
            self.hidden_activation = 'relu'
        if not hasattr(self, 'valid_util_types'):
            self.valid_util_types = ('weight', 'contribution', 'adaptable_contribution')

        # A checkpoint written by the broken code has ages well past maturity but
        # an all-zero utility tensor: no utility was ever computed, so every
        # replacement went to the lowest channel indices. Resuming such a run is
        # possible -- utility is recomputed from the next step on and the ranking
        # starts working -- but the age distribution is already locked in, and the
        # network has spent the whole run training with replacement disabled.
        import warnings
        if self.util_type != 'weight':
            ages_max = max((float(a.max()) for a in self.ages), default=0.0)
            util_max = max((float(u.abs().max()) for u in self.util), default=0.0)
            if ages_max > self.maturity_threshold and util_max == 0.0:
                warnings.warn(
                    "Resuming a ResGnT checkpoint written before the utility fix: "
                    "ages are past maturity (max={0:.0f}) but the utility tensor is "
                    "all-zero, i.e. the run so far never ranked neurons by utility "
                    "and all replacements hit the lowest channel indices. Ranking "
                    "resumes correctly from the next step, but the age distribution "
                    "is already biased and the results of that run are not valid "
                    "CBP results.".format(ages_max),
                    RuntimeWarning, stacklevel=2)

    @staticmethod
    def _abs_mean_over_channels(features):
        """Spatial mean of |activation| -> one scalar per channel."""
        if features.dim() == 2:
            return features.abs().mean(dim=0)
        return features.abs().mean(dim=(0, 2, 3))

    @staticmethod
    def _channel_magnitude(layer):
        """
        Mean |weight| over the input side of a layer -> one scalar per output
        channel. This is the `input_wight_mag` term of 'adaptable_contribution'.

        `layer` is the torch module itself (nn.Linear / nn.Conv2d), not its weight
        tensor. Generic over layer type: for Linear (out, in) the mean is over
        `in`; for Conv2d (out, in, kh, kw) it is over `in, kh, kw`. Both give a
        per-output-channel number with the same semantics, so the divisor stays
        comparable across architectures.
        """
        return layer.weight.data.abs().flatten(start_dim=1).mean(dim=1)

    @staticmethod
    def _out_size(layer):
        """Output width of a Conv2d / Linear layer (Conv2d has out_channels, Linear has out_features)."""
        return layer.out_channels if isinstance(layer, Conv2d) else layer.out_features

    def rebind(self, net):
        """
        Re-attach this GnT to a live network.

        ResGnT is checkpointed as a whole object, so the net it holds after unpickling
        is a DEAD COPY. Without rebinding, every later generate-and-test mutates that
        copy and the network being trained never loses a single neuron -- a silent
        fallback to BP. CBPLearner.load_state() calls this for exactly that reason.

        The layer lists are recomputed from the live net; the learned statistics
        (util / ages / running activation sums) are keyed by channel index and are
        kept, but only if the architecture still matches.
        """
        old_shape = [self._out_size(w) for w in self.weight_layers]
        self.net = net
        self.weight_layers = []
        self.bn_layers = []
        self.get_weight_layers(nn_module=self.net)
        new_shape = [self._out_size(w) for w in self.weight_layers]
        if old_shape != new_shape:
            raise ValueError(
                "rebind(): architecture mismatch. Checkpoint has out sizes {0}, "
                "live network has {1}. Utility/age statistics cannot be carried "
                "over.".format(old_shape, new_shape))
        self.num_hidden_layers = len(self.weight_layers) - 1
        return self

    def get_weight_layers(self, nn_module: torch.nn.Module):
        if isinstance(nn_module, Conv2d) or isinstance(nn_module, Linear):
            self.weight_layers.append(nn_module)
        elif isinstance(nn_module, BatchNorm2d):
            self.bn_layers.append(nn_module)
        else:
            for m in nn_module.children():
                if hasattr(nn_module, 'downsample'):
                    if nn_module.downsample == m:   continue
                self.get_weight_layers(nn_module=m)

    def compute_std(self, hidden_activation):
        stds = []
        gain = calculate_gain(nonlinearity=hidden_activation)
        for i in range(self.num_hidden_layers):
            stds.append(get_layer_std(layer=self.weight_layers[i], gain=gain))
        stds.append(get_layer_std(layer=self.weight_layers[-1], gain=1))
        return stds

    def test_features(self, features):
        """
        Args:
            features: Activation values in the neural network
        Returns:
            Features to replace in each layer, Number of features to replace in each layer
        """
        features_to_replace = [empty(0, dtype=long) for _ in range(self.num_hidden_layers)]
        num_features_to_replace = [0 for _ in range(self.num_hidden_layers)]
        if self.replacement_rate == 0:
            return features_to_replace, num_features_to_replace

        for i in range(self.num_hidden_layers):
            self.ages[i] += 1
            # Adam-style bias-correction factor, from the post-increment age so it
            # matches upstream lop/algos/gnt.py::update_utility.
            bias_correction = 1 - self.decay_rate ** self.ages[i]
            """
            Update feature stats
            """
            with torch.no_grad():
                feature_mag = self._abs_mean_over_channels(features[i])
                # nan_to_num: a NaN would otherwise leak into the running sums and
                # freeze the whole layer's ranking. Mapping it to 0 marks the
                # channel as useless, which is the safe direction.
                self.mean_feature_mag[i] += (1 - self.decay_rate) * torch.nan_to_num(feature_mag)
                if features[i].dim() == 2:
                    feature_mean = features[i].mean(dim=0)
                else:
                    feature_mean = features[i].mean(dim=(0, 2, 3))
                self.mean_feature_act[i] += (1 - self.decay_rate) * torch.nan_to_num(feature_mean)
            """
            Find the no. of features to replace
            """
            eligible_feature_indices = where(self.ages[i] > self.maturity_threshold)[0]
            if eligible_feature_indices.shape[0] == 0:
                continue
            self.accumulated_num_features_to_replace[i] += self.num_new_features_to_replace[i]

            """
            Case when the number of features to be replaced is between 0 and 1.
            """
            num_new_features_to_replace = int(self.accumulated_num_features_to_replace[i])
            self.accumulated_num_features_to_replace[i] -= num_new_features_to_replace

            if num_new_features_to_replace == 0: continue

            """
            Calculate utility
            """
            with torch.no_grad():
                next_layer = self.weight_layers[i + 1]
                if isinstance(next_layer, Linear):
                    output_wight_mag = next_layer.weight.data.abs().mean(dim=0)
                elif isinstance(next_layer, Conv2d):
                    output_wight_mag = next_layer.weight.data.abs().mean(dim=(0, 2, 3))

                if self.util_type == 'weight':
                    new_util = output_wight_mag
                elif self.util_type == 'contribution':
                    new_util = output_wight_mag * self.mean_feature_mag[i]
                else:   # 'adaptable_contribution'
                    # gnT's most expressive utility:
                    #     u = |mean|a| - EMA[a]| * ||W_out,col|| / ||W_in,row||
                    # i.e. how much this channel's activation DEVIATES from its own
                    # recent average (only a changing channel carries information),
                    # weighted by how strongly it is read out, normalised by how
                    # large its own incoming weights are.
                    #
                    # EMA[a] must be bias-corrected: mean_feature_act is a decayed
                    # running sum, so it is squashed toward 0 during the first
                    # ~1/(1-decay_rate) steps. Without the correction the deviation
                    # term is dominated by that build-up transient, and the ranking
                    # is pure noise exactly when the first replacement decisions are
                    # made. Same convention as lop/algos/gnt.py::update_utility.
                    bias_corrected_act = self.mean_feature_act[i] / bias_correction
                    feature_dev = torch.nan_to_num(
                        feature_mag - bias_corrected_act.abs())
                    input_wight_mag = self._channel_magnitude(self.weight_layers[i])
                    new_util = (output_wight_mag * feature_dev.abs()
                                / input_wight_mag.clamp_min(1e-12))

                self.util[i] = new_util

            """
            Find features to replace in the current layer
            """
            new_features_to_replace = topk(-self.util[i][eligible_feature_indices], num_new_features_to_replace)[1]
            new_features_to_replace = eligible_feature_indices[new_features_to_replace]

            """
            Initialize utility for new features

            A newborn neuron must start from a CLEAN utility estimate. If the
            activation statistics of the killed neuron are inherited, the newborn
            is scored with the dead unit's history, stays pinned at the bottom of
            the ranking, and gets killed again as soon as it matures -- the
            "revolving door" where a handful of slots absorb 100% of the
            replacements while the rest of the network is never touched.
            """
            self.util[i][new_features_to_replace] = 0
            self.mean_feature_mag[i][new_features_to_replace] = 0
            self.mean_feature_act[i][new_features_to_replace] = 0

            num_features_to_replace[i] = num_new_features_to_replace
            features_to_replace[i] = new_features_to_replace

        return features_to_replace, num_features_to_replace

    def gen_new_features(self, features_to_replace, num_features_to_replace):
        """
        Generate new features: Reset input and output weights for low utility features
        """
        with torch.no_grad():
            for i in range(self.num_hidden_layers):
                if num_features_to_replace[i] == 0:
                    continue
                current_layer, next_layer = self.weight_layers[i], self.weight_layers[i+1]

                current_layer.weight.data[features_to_replace[i], :] *= 0.0
                current_layer.weight.data[features_to_replace[i], :] += \
                    empty([num_features_to_replace[i]] + list(current_layer.weight.shape[1:]), device=self.device).normal_(std=self.stds[i])

                current_layer.bias.data[features_to_replace[i]] *= 0.0
                """
                Set the outgoing weights and ages to zero
                """
                next_layer.weight.data[:, features_to_replace[i]] = 0
                self.ages[i][features_to_replace[i]] = 0
                """
                Reset the corresponding batchnorm layers
                """
                self.bn_layers[i].bias[features_to_replace[i]] *= 0.0
                self.bn_layers[i].weight[features_to_replace[i]] *= 0.0
                self.bn_layers[i].weight[features_to_replace[i]] += 1.0
                self.bn_layers[i].running_mean[features_to_replace[i]] *= 0.0
                self.bn_layers[i].running_var[features_to_replace[i]] *= 0.0
                self.bn_layers[i].running_var[features_to_replace[i]] += 1.0

    def gen_and_test(self, features):
        """
        Perform generate-and-test
        :param features: activation of hidden units in the neural network
        """
        if not isinstance(features, list):
            print('features passed to generate-and-test should be a list')
            sys.exit()
        features_to_replace, num_features_to_replace = self.test_features(features=features)
        self.gen_new_features(features_to_replace, num_features_to_replace)