import tensorflow as tf

from awp_tf.trainers import trainer
from awp_tf.api import layer_scales_selector
from awp_tf.api.awp_processors import local_distribution_compared_with_global_reversed
from awp_tf.api.awp_params import AWPParams
from awp_tf.attacks.attack import EvasionAttack
from awp_tf.losses.loss import AdversarialLoss

class Trainer(trainer.Trainer):

    def __init__(
            self,
            classifier: tf.keras.Model,
            attack: EvasionAttack,
            adversarial_loss: AdversarialLoss,
            layer_scales: tuple[float, ...] | None = None,
            awp_params=AWPParams(),
            validation_attack=None,
    ):
        super().__init__(classifier, attack, adversarial_loss, validation_attack=validation_attack)
        ls = layer_scales
        if ls is None:
            ls = layer_scales_selector.select_evenly(self._classifier)
        self._batch_processor = local_distribution_compared_with_global_reversed.AWP(self._classifier, self._robust_loss, self._attack, ls, awp_params)

    def _train_batches(self, dataset):
        train_iter = iter(dataset)
        support_iter = iter(dataset)
        for step, ((x_batch, y_batch), (x_support, y_support)) in enumerate(zip(train_iter, support_iter)):
            self._run_batch(x_batch, y_batch, step + 1, x_support, y_support)

    def _run_batch(self, x_batch: tf.Tensor, y_batch: tf.Tensor, step: int, supporting_x_batch, supporting_y_batch):
        self._callback_list.on_batch_begin(step)

        batch_results = self._batch_processor.batch_process(x_batch, y_batch, supporting_x_batch, supporting_y_batch)
        self._update_metrics(y_batch, batch_results)

        self._callback_list.on_batch_end(step, self._collect_train_logs())
