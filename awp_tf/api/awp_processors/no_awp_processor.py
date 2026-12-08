import tensorflow as tf
from tensorflow import keras

from awp_tf.api.awp_params import AWPParams
from awp_tf.losses.loss import AdversarialLoss
from awp_tf.attacks.attack import EvasionAttack


class AWP:
    def __init__(
            self,
            classifier: keras.Model,
            robust_loss:AdversarialLoss,
            attack: EvasionAttack,
            used_layers: tuple[float, ...],
            awp_params: AWPParams = AWPParams()
    ):
        self._classifier = classifier
        self._robust_loss = robust_loss
        self._attack = attack

        self._alternate_iteration = awp_params.alternate_iterations
        self._awp_steps = awp_params.steps


    @tf.function(jit_compile=True)
    def batch_process(
            self,
            x_batch: tf.Tensor,
            y_batch: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:

        original_x_batch_adv = self._attack.generate(x_batch, y_batch)
        validation_data = self._validation_metrics(x_batch, y_batch, original_x_batch_adv)

        gradient = self._calculate_gradient_for_update(x_batch, y_batch, original_x_batch_adv)
        self._classifier.optimizer.apply(gradient)

        return validation_data


    def _calculate_gradient_for_update(self, x, y, x_adv):
        with tf.GradientTape() as tape:
            robust_loss = self._robust_loss.calculate_gradient_step_loss(x, y, x_adv, self._classifier)
        return tape.gradient(robust_loss, self._classifier.trainable_variables)


    def _validation_metrics(self, x, y, x_adv) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        logits_clean = self._classifier(x, training=False)
        loss_on_clean_examples = self._classifier.loss(y_true=y, y_pred=logits_clean)
        logits_adv = self._classifier(x_adv, training=False)
        loss_on_adversarial_examples = self._classifier.loss(y_true=y, y_pred=logits_adv)
        return loss_on_clean_examples, logits_clean, loss_on_adversarial_examples, logits_adv
