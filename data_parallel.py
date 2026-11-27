
import torch
import torch.nn as nn
import torch.distributed as dist
import contextlib

import process_group_manager as pgm


class DataParallelNaive(nn.Module):
    """
    Wraps an existing model and synchronizes
    parameter gradients across data-parallel ranks.
    """

    def __init__(self, module):
        super().__init__()

        # TODO 1:
        # Store the original model as a submodule.
        self.module = module

        # TODO 2:
        # Flag controlling whether backward hooks
        # should synchronize gradients.
        self.require_backward_grad_sync = True

        # TODO 3:
        # Register hooks for all trainable parameters.
        self.register_backward_hooks()

    def forward(self, *args, **kwargs):
        """
        DP does not change the model's forward math.
        Simply delegate to the original model.
        """

        # TODO 4:
        # Forward arbitrary inputs to the wrapped model.
        return self.module(*args, **kwargs)

    def register_backward_hooks(self):
        """
        Register one post-accumulate hook per
        trainable parameter.
        """

        for param in self.module.parameters():

            # TODO 5:
            # Skip parameters that don't require gradients.
            if param.requires_grad is False:
                continue

            # TODO 6:
            # Register self._allreduce_grad as the hook.
            param.register_post_accumulate_grad_hook(self._allreduce_grad)

    def _allreduce_grad(self, param):
        """
        Called after param.grad has been accumulated.

        IMPORTANT:
        This hook receives the PARAMETER, not
        the gradient tensor directly.
        """

        # TODO 7:
        # Skip synchronization during accumulation.
        if not self.require_backward_grad_sync:
            return
        grad = param.grad

        # TODO 8:
        # Access the parameter's accumulated gradient.
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=pgm.process_group_manager.dp_group)
        grad /= pgm.process_group_manager.dp_world_size
        if grad is None:
            return

    @contextlib.contextmanager
    def no_sync(self):
        """
        Temporarily disable gradient synchronization
        during gradient accumulation.
        """

        # TODO 11:
        # Save the previous flag value.
        previous_state = self.require_backward_grad_sync

        try:
            # TODO 12:
            # Disable gradient synchronization.
            self.require_backward_grad_sync = False

            yield

        finally:
            # TODO 13:
            # Restore the previous flag value.
            self.require_backward_grad_sync = previous_state
