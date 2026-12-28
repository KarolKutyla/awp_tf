from dataclasses import dataclass, replace

import tensorflow as tf
from tensorflow import keras

from awp_tf.api.awp_params import AWPParams


class Calculator:
    def __init__(
            self,
            classifier: tf.keras.Model,
            layer_scales: tuple[float, ...],
            params: AWPParams
    ):
        self._data_dtype = classifier.weights[0].dtype
        self._step_size: tf.Tensor = tf.cast(params.step_size, dtype=self._data_dtype)
        self._perturbation_size_constraint: tf.Tensor = tf.cast(params.perturbation_size_constraint, dtype=self._data_dtype)
        self._alternate_distribution_tradeoff: tf.Tensor = tf.cast(params.alternate_distribution_tradeoff, dtype=self._data_dtype)
        self._learning_rate = classifier.optimizer.learning_rate
        self._classifier = classifier

        self._max_step = tf.constant(0.1, dtype=self._data_dtype)
        self._min_step = tf.constant(0.001, dtype=self._data_dtype)

        self._layer_scales = layer_scales
        self._applied_layers: tuple[int, ...] = tuple(i for i, value in enumerate(self._layer_scales) if value != 0.0)
        self._saved_weights: tuple[tf.Variable, ...] = _initiate_memory_for_weight_perturbations(classifier, self._applied_layers)
        self._weight_perturbations: tuple[tf.Variable, ...] = _initiate_memory_for_weight_perturbations(classifier, self._applied_layers)
        self._weight_norms: tuple[tf.Variable, ...] = _initiate_memory_for_weight_norms(self._weight_perturbations)


    def initiate_state_for_batch_process(self, classifier: keras.Model) -> None:
        for i, classifier_idx in enumerate(self._applied_layers):
            self._saved_weights[i].assign(classifier.trainable_variables[classifier_idx])
            self._weight_perturbations[i].assign(tf.zeros_like(classifier.trainable_variables[classifier_idx]))
            self._weight_norms[i].assign(tf.norm(classifier.trainable_variables[classifier_idx]))


    def apply_weight_perturbations(self, classifier: keras.Model):
        for idx, perturbation, original_weight in zip(self._applied_layers, self._weight_perturbations, self._saved_weights):
            classifier.trainable_variables[idx].assign(original_weight.value() + perturbation.value())


    def restore_original_weights(self, classifier: keras.Model) -> None:
        for idx, old_value in zip(self._applied_layers, self._saved_weights):
            classifier.trainable_variables[idx].assign(old_value)


    def calculate_weight_perturbation(self, gradients: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, perturbation, norm in zip(self._applied_layers, gradients, self._weight_perturbations, self._weight_norms):
            step_direction = tf.math.divide_no_nan(gradient, tf.norm(gradient))
            step = step_direction * norm * self._layer_scales[idx] * self._step_size
            perturbation.assign(step)

    def calculate_lr_matching_weight_perturbation(self, gradients: tuple[tf.Tensor, ...]) -> None:
        learning_rate = self._classifier.optimizer.learning_rate
        learning_rate = tf.minimum(learning_rate, self._max_step)
        learning_rate = tf.maximum(learning_rate, self._min_step)

        for idx, gradient, perturbation, norm in zip(self._applied_layers, gradients, self._weight_perturbations, self._weight_norms):
            step_direction = tf.math.divide_no_nan(gradient, tf.norm(gradient))
            step = step_direction * norm * self._layer_scales[idx] * learning_rate
            perturbation.assign(step)


    def calculate_completely_random_perturbation(self, gradients: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, perturbation, norm in zip(self._applied_layers, gradients, self._weight_perturbations, self._weight_norms):
            random_perturbation = tf.random.normal(shape=gradient.shape)
            random_direction = tf.math.divide_no_nan(random_perturbation, tf.norm(random_perturbation))
            step = random_direction * norm * self._layer_scales[idx] * self._step_size
            perturbation.assign(step)


    def calculate_random_perturbation_that_match_gradient_sign(self, gradients: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, perturbation, norm in zip(self._applied_layers, gradients, self._weight_perturbations, self._weight_norms):
            random_perturbation = tf.random.normal(shape=gradient.shape)
            random_perturbation_correct_direction = tf.abs(random_perturbation) * tf.sign(gradient)
            normalised_pert = tf.math.divide_no_nan(random_perturbation_correct_direction, tf.norm(random_perturbation_correct_direction))
            step = normalised_pert * norm * self._layer_scales[idx] * self._step_size
            perturbation.assign(step)


    def calculate_random_perturbation_opposing_gradient_direction(self, gradients: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, perturbation, norm in zip(self._applied_layers, gradients, self._weight_perturbations, self._weight_norms):
            random_perturbation = tf.random.normal(shape=gradient.shape)
            random_perturbation_with_opposing_direction = tf.abs(random_perturbation) * -tf.sign(gradient)
            normalised_pert = tf.math.divide_no_nan(random_perturbation_with_opposing_direction, tf.norm(random_perturbation_with_opposing_direction))
            step = normalised_pert * norm * self._layer_scales[idx] * self._step_size
            perturbation.assign(step)

    def calculate_mix_of_random_matching_and_normal_perturbation(self, gradients: tuple[tf.Tensor, ...], random_weight: float):
        for idx, gradient, perturbation, norm in zip(self._applied_layers, gradients, self._weight_perturbations, self._weight_norms):
            random_perturbation = tf.random.normal(shape=gradient.shape)
            random_perturbation_correct_direction = tf.abs(random_perturbation) * tf.sign(gradient)
            normalised_random_pert = tf.math.divide_no_nan(random_perturbation_correct_direction, tf.norm(random_perturbation_correct_direction))
            normalised_step = tf.math.divide_no_nan(gradient, tf.norm(gradient))
            normalised_weight = 1.0 - random_weight
            mix = (random_weight * normalised_random_pert) + (normalised_weight * normalised_step)
            normalised_mix = tf.math.divide_no_nan(mix, tf.norm(mix))

            step = normalised_mix * norm * self._layer_scales[idx] * self._step_size
            perturbation.assign(step)


    def calculate_only_when_direction_matches_global(self, gradients: tuple[tf.Tensor, ...], global_gradients: tuple[tf.Tensor, ...]):
        for idx, gradient, global_grad, perturbation, norm in zip(self._applied_layers, gradients, global_gradients, self._weight_perturbations, self._weight_norms):
            same_sign = (
                    (gradient == 0)
                    | (global_grad == 0)
                    | (tf.sign(gradient) == tf.sign(global_grad))
            )
            mask = tf.cast(same_sign, gradient.dtype)

            gradient_direction = tf.math.divide_no_nan(gradient, tf.norm(gradient))
            masked = gradient_direction * mask
            masked_direction = tf.math.divide_no_nan(masked, tf.norm(masked))

            masked_step = masked_direction * norm * self._layer_scales[idx] * self._step_size
            perturbation.assign(masked_step)


    def calculate_only_when_direction_doesnt_match_global(self, gradients: tuple[tf.Tensor, ...], global_gradients: tuple[tf.Tensor, ...]):
        for idx, gradient, global_grad, perturbation, norm in zip(self._applied_layers, gradients, global_gradients, self._weight_perturbations, self._weight_norms):
            different_sign = (
                    (gradient == 0)
                    | (global_grad == 0)
                    | (tf.sign(gradient) != tf.sign(global_grad))
            )
            mask = tf.cast(different_sign, gradient.dtype)

            gradient_direction = tf.math.divide_no_nan(gradient, tf.norm(gradient))
            masked = gradient_direction * mask
            masked_direction = tf.math.divide_no_nan(masked, tf.norm(masked))

            masked_step = masked_direction * norm * self._layer_scales[idx] * self._step_size
            perturbation.assign(masked_step)


    def calculate_random_perturbation_for_smooth_params(self, gradients: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, perturbation, norm in zip(
                self._applied_layers, gradients, self._weight_perturbations, self._weight_norms
        ):
            gradient_norm = tf.abs(gradient)
            gradient_norm_avg = tf.reduce_mean(gradient_norm)
            smooth_params_mask = tf.cast(
                gradient_norm <= gradient_norm_avg,
                gradient.dtype,
            )

            random_values = tf.random.normal(shape=gradient.shape)
            random_values_matching_gradient_signs = tf.abs(random_values) * tf.sign(gradient)

            random_smooth_values = random_values_matching_gradient_signs * smooth_params_mask
            perturbation_direction = tf.math.divide_no_nan(random_smooth_values, tf.norm(random_smooth_values))
            step = perturbation_direction * norm * self._layer_scales[idx] * self._step_size

            perturbation.assign(step)


    def calculate_random_perturbation_for_steep_params(self, gradients: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, perturbation, norm in zip(
                self._applied_layers, gradients, self._weight_perturbations, self._weight_norms
        ):
            gradient_norm = tf.abs(gradient)
            gradient_norm_avg = tf.reduce_mean(gradient_norm)
            steep_params_mask = tf.cast(
                gradient_norm > gradient_norm_avg,
                gradient.dtype,
            )

            random_values = tf.random.normal(shape=gradient.shape)
            random_values_matching_gradient_signs = tf.abs(random_values) * tf.sign(gradient)

            random_steep_values = random_values_matching_gradient_signs * steep_params_mask
            perturbation_direction = tf.math.divide_no_nan(random_steep_values, tf.norm(random_steep_values))
            step = perturbation_direction * norm * self._layer_scales[idx] * self._step_size

            perturbation.assign(step)


    def get_applied_layers_indices(self):
        return self._applied_layers


    def calculate_random_multi_batch_perturbation_for_single_steep_params(self, gradients: tuple[tf.Tensor, ...], gradients_alt: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, gradient_alt, perturbation, norm in zip(
                self._applied_layers, gradients, gradients_alt, self._weight_perturbations, self._weight_norms
        ):
            gradient_norm = tf.abs(gradient)
            gradient_norm_avg = tf.reduce_mean(gradient_norm)
            steep_params_mask = tf.cast(
                gradient_norm > gradient_norm_avg,
                gradient.dtype,
            )

            gradient_alt_norm = tf.abs(gradient_alt)
            gradient_alt_norm_avg = tf.reduce_mean(gradient_alt_norm)
            alt_steep_params_mask = tf.cast(
                gradient_alt_norm > gradient_alt_norm_avg,
                gradient_alt.dtype,
            )

            same_sign_mask = tf.cast(
                tf.sign(gradient) == tf.sign(gradient_alt),
                gradient.dtype,
            )
            single_steep_mask = same_sign_mask & (steep_params_mask | alt_steep_params_mask)

            random_values = tf.random.normal(shape=gradient.shape)
            random_values_matching_gradient_signs = tf.abs(random_values) * tf.sign(gradient)

            random_steep_values = random_values_matching_gradient_signs * single_steep_mask
            perturbation_direction = tf.math.divide_no_nan(random_steep_values, tf.norm(random_steep_values))
            step = perturbation_direction * norm * self._layer_scales[idx] * self._step_size

            perturbation.assign(step)



    def calculate_random_multi_batch_perturbation_for_double_steep_params(self, gradients: tuple[tf.Tensor, ...], gradients_alt: tuple[tf.Tensor, ...]) -> None:
        for idx, gradient, gradient_alt, perturbation, norm in zip(
                self._applied_layers, gradients, gradients_alt, self._weight_perturbations, self._weight_norms
        ):
            gradient_norm = tf.abs(gradient)
            gradient_norm_avg = tf.reduce_mean(gradient_norm)
            steep_params_mask = tf.cast(
                gradient_norm > gradient_norm_avg,
                gradient.dtype,
            )

            gradient_alt_norm = tf.abs(gradient_alt)
            gradient_alt_norm_avg = tf.reduce_mean(gradient_alt_norm)
            alt_steep_params_mask = tf.cast(
                gradient_alt_norm > gradient_alt_norm_avg,
                gradient_alt.dtype,
            )

            same_sign_mask = tf.cast(
                tf.sign(gradient) == tf.sign(gradient_alt),
                gradient.dtype,
            )
            double_steep_mask = same_sign_mask & steep_params_mask & alt_steep_params_mask

            random_values = tf.random.normal(shape=gradient.shape)
            random_values_matching_gradient_signs = tf.abs(random_values) * tf.sign(gradient)

            random_steep_values = random_values_matching_gradient_signs * double_steep_mask
            perturbation_direction = tf.math.divide_no_nan(random_steep_values, tf.norm(random_steep_values))
            step = perturbation_direction * norm * self._layer_scales[idx] * self._step_size

            perturbation.assign(step)



def _initiate_memory_for_weight_perturbations(classifier: keras.Model, indices_of_selected_layers: tuple[int, ...]) -> tuple[tf.Variable, ...]:
    return tuple(
        tf.Variable(
            tf.zeros_like(classifier.trainable_weights[idx]),
            trainable=False,
        )
        for idx in indices_of_selected_layers
    )


def _initiate_memory_for_weight_norms(weight_perturbations: tuple[tf.Variable, ...]) -> tuple[tf.Variable, ...]:
    return tuple(
        tf.Variable(
            tf.norm(perturbation), trainable=False
        )
        for perturbation in weight_perturbations
    )
