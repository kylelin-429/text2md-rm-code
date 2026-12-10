"""Read-only native evaluation using the same packed forward path as training."""
import json
import os
from pathlib import Path


def apply():
    if os.environ.get('MDRM_EVAL_ONLY') != '1':
        return
    from swift.megatron.trainers.base import BaseMegatronTrainer
    import torch.distributed as dist

    def evaluate_only(self, train_dataset, val_dataset):
        _, iterator = self.setup_training(train_dataset, val_dataset)
        iteration = self.state.iteration
        metrics = self.evaluate(iterator)
        if self.state.iteration != iteration:
            raise RuntimeError('Read-only evaluation advanced the optimizer')
        if dist.get_rank() == 0:
            Path(self.args.output_dir,'native-eval.json').write_text(json.dumps({
                'checkpoint':self.args.mcore_model,'iteration':iteration,
                'optimizer_updates':0,'metrics':metrics},indent=2))
        self.finalize_training()

    BaseMegatronTrainer.train = evaluate_only


apply()
