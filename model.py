"""
Spiking Neural Network Model

3-layer SNN with Recurrent Synaptic (RSynaptic) neurons for velocity prediction.
"""

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class SNN3(nn.Module):
    """
    3-layer Spiking Neural Network for velocity prediction.

    Architecture:
        Input (96 channels for indy, 192 for loco)
        -> fc1 (Linear) -> dropout -> rsyn1 (RSynaptic, reset='zero') -> 50 neurons
        -> fc2 (Linear) -> dropout -> rsyn2 (RSynaptic, reset='zero') -> 50 neurons
        -> fc3 (Linear) -> dropout -> rsyn3 (RSynaptic, reset='zero') -> 50 neurons
        -> fc_out (Linear) -> lif_out (Leaky LIF, reset='none') -> 2 neurons

    The three hidden layers use RSynaptic, a second-order recurrent leaky
    integrate-and-fire neuron: each tracks a synaptic current (syn) and a
    membrane potential (mem), and its output spikes are fed back through a
    learned all-to-all recurrent connection. Their state is threaded across
    timesteps as a (spk, syn, mem) triple.

    The output layer uses a plain Leaky (LIF) neuron with a single membrane
    state and no recurrence, for a stable smooth readout. The output is its
    membrane potential, not spikes, allowing smooth regression of velocity.
    """

    def __init__(
        self,
        input_size: int = 96,
        hidden_size: int = 50,
        output_size: int = 2,
        tau: float = 0.96,
        alpha: float = 0.9,
        threshold: float = 1.0,
        dropout_p: float = 0.2,
        device: str = "cpu",
    ):
        """
        Args:
            input_size: Number of input channels (96 for indy, 192 for loco)
            hidden_size: Neurons per hidden layer (default 50)
            output_size: Output dimensions (default 2 for x,y velocity)
            tau: Membrane potential decay factor (beta) (default 0.96)
            alpha: Synaptic current decay factor (alpha) (default 0.9)
            threshold: Spike threshold voltage (default 1.0)
            dropout_p: Dropout probability (default 0.2)
            device: Torch device
        """
        super().__init__()

        self.device = device
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Surrogate gradient for backpropagation through spikes
        spike_grad = surrogate.fast_sigmoid(slope=20)

        # Linear layers (no bias)
        self.fc1 = nn.Linear(input_size, hidden_size, bias=False, device=device)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bias=False, device=device)
        self.fc3 = nn.Linear(hidden_size, hidden_size, bias=False, device=device)
        self.fc_out = nn.Linear(hidden_size, output_size, bias=False, device=device)

        # RSynaptic neurons for hidden layers (reset to zero on spike).
        # all_to_all=True with linear_features=<size> creates a learned
        # recurrent connection feeding output spikes back into the layer.
        rsyn_params = {
            "alpha": alpha,
            "beta": tau,
            "spike_grad": spike_grad,
            "threshold": threshold,
            "all_to_all": True,
            "learn_alpha": False,
            "learn_beta": False,
            "learn_threshold": True,
            "learn_recurrent": True,
            "reset_mechanism": "zero",
        }

        self.rsyn1 = snn.RSynaptic(linear_features=hidden_size, **rsyn_params)
        self.rsyn2 = snn.RSynaptic(linear_features=hidden_size, **rsyn_params)
        self.rsyn3 = snn.RSynaptic(linear_features=hidden_size, **rsyn_params)

        # Plain Leaky (LIF) neuron for output (no reset - accumulates for smooth
        # output, no recurrence - single membrane state for a stable readout)
        self.lif_out = snn.Leaky(
            beta=tau,
            spike_grad=spike_grad,
            threshold=threshold,
            learn_beta=False,
            learn_threshold=True,
            reset_mechanism="none",
        )

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_p)

        # Neuron states (initialized in reset())
        self.state1 = None
        self.state2 = None
        self.state3 = None
        self.state_out = None

    def reset(self):
        """Reset neuron states to initial state.

        Hidden layers (RSynaptic) carry a (spk, syn, mem) triple; the output
        layer (Leaky) carries a single membrane state.
        """
        self.state1 = self.rsyn1.init_rsynaptic()
        self.state2 = self.rsyn2.init_rsynaptic()
        self.state3 = self.rsyn3.init_rsynaptic()
        self.state_out = self.lif_out.init_leaky()

    def forward(
        self,
        x: torch.Tensor,
        return_spikes: bool = False,
        return_spike_count: bool = False,
    ):
        """
        Forward pass through the SNN.

        Args:
            x: Input tensor of shape (batch, channels, window)
            return_spikes: If True, return mean spike activity per layer (detached)
            return_spike_count: If True, also return a differentiable mean spike
                rate (summed over hidden layers, averaged over timesteps) for use
                as an L1 spike-count penalty during training

        Returns:
            mem_rec: Output membrane potentials, shape (batch, 2, window)
            spike_activity: Array of mean spike rates per layer (if return_spikes)
            spike_rate: Differentiable scalar spike rate (if return_spike_count)
        """
        window = x.shape[2]

        # Initialize neuron states: (spk, syn, mem) for RSynaptic hidden layers,
        # single membrane for the Leaky output layer
        spk1, syn1, mem1 = self.rsyn1.init_rsynaptic()
        spk2, syn2, mem2 = self.rsyn2.init_rsynaptic()
        spk3, syn3, mem3 = self.rsyn3.init_rsynaptic()
        mem_out = self.lif_out.init_leaky()

        mem_rec = []
        spike_activity = x.mean().cpu().detach().numpy()
        spike_count = torch.zeros((), device=x.device)  # differentiable accumulator

        # Process each timestep
        for step in range(window):
            # Layer 1
            cur1 = self.dropout(self.fc1(x[:, :, step]))
            spk1, syn1, mem1 = self.rsyn1(cur1, spk1, syn1, mem1)
            spike_activity1 = spk1.mean().cpu().detach().numpy()

            # Layer 2
            cur2 = self.dropout(self.fc2(spk1))
            spk2, syn2, mem2 = self.rsyn2(cur2, spk2, syn2, mem2)
            spike_activity2 = spk2.mean().cpu().detach().numpy()

            # Layer 3
            cur3 = self.dropout(self.fc3(spk2))
            spk3, syn3, mem3 = self.rsyn3(cur3, spk3, syn3, mem3)
            spike_activity3 = spk3.mean().cpu().detach().numpy()

            # Accumulate differentiable spike rate across hidden layers
            if return_spike_count:
                spike_count = spike_count + spk1.mean() + spk2.mean() + spk3.mean()

            # Output layer (no dropout, plain Leaky LIF)
            cur_out = self.fc_out(spk3)
            _, mem_out = self.lif_out(cur_out, mem_out)

            mem_rec.append(mem_out)

        result = torch.stack(mem_rec, dim=2)

        if return_spike_count:
            return result, spike_count / window
        if return_spikes:
            return result, np.array([
                spike_activity, spike_activity1, spike_activity2, spike_activity3
            ])
        return result

    def forward_with_captures(self, x: torch.Tensor) -> dict:
        """
        Forward pass capturing intermediate activations for metrics.

        Args:
            x: Input tensor of shape (batch, channels, window)

        Returns:
            Dictionary with predictions and captured activations
        """
        window = x.shape[2]

        spk1, syn1, mem1 = self.rsyn1.init_rsynaptic()
        spk2, syn2, mem2 = self.rsyn2.init_rsynaptic()
        spk3, syn3, mem3 = self.rsyn3.init_rsynaptic()
        mem_out = self.lif_out.init_leaky()

        mem_rec = []
        all_spk1, all_spk2, all_spk3 = [], [], []
        all_inp_fc1, all_inp_fc2, all_inp_fc3, all_inp_fc_out = [], [], [], []

        for step in range(window):
            inp = x[:, :, step]
            all_inp_fc1.append(inp.clone())

            # Layer 1
            cur1 = self.fc1(inp)
            spk1, syn1, mem1 = self.rsyn1(cur1, spk1, syn1, mem1)
            all_spk1.append(spk1.clone())
            all_inp_fc2.append(spk1.clone())

            # Layer 2
            cur2 = self.fc2(spk1)
            spk2, syn2, mem2 = self.rsyn2(cur2, spk2, syn2, mem2)
            all_spk2.append(spk2.clone())
            all_inp_fc3.append(spk2.clone())

            # Layer 3
            cur3 = self.fc3(spk2)
            spk3, syn3, mem3 = self.rsyn3(cur3, spk3, syn3, mem3)
            all_spk3.append(spk3.clone())
            all_inp_fc_out.append(spk3.clone())

            # Output (plain Leaky LIF)
            cur_out = self.fc_out(spk3)
            _, mem_out = self.lif_out(cur_out, mem_out)
            mem_rec.append(mem_out)

        return {
            "predictions": torch.stack(mem_rec, dim=2),
            "all_spk1": all_spk1,
            "all_spk2": all_spk2,
            "all_spk3": all_spk3,
            "all_inp_fc1": all_inp_fc1,
            "all_inp_fc2": all_inp_fc2,
            "all_inp_fc3": all_inp_fc3,
            "all_inp_fc_out": all_inp_fc_out,
        }
