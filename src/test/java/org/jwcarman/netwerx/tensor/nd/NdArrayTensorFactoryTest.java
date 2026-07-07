package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorFactoryTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    @Nested
    class Creation {

        @Test
        void zeros_are_all_zero() {
            var tensor = factory.zeros(2, 3);
            assertThat(tensor.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(tensor.valueAt(0, 0)).isZero();
            assertThat(tensor.valueAt(1, 2)).isZero();
        }

        @Test
        void filled_repeats_the_value() {
            var tensor = factory.filled(7.0, 2);
            assertThat(tensor.valueAt(0)).isEqualTo(7.0);
            assertThat(tensor.valueAt(1)).isEqualTo(7.0);
        }

        @Test
        void of_stores_data_in_row_major_order() {
            var tensor = factory.of(new int[]{2, 2}, new double[]{1, 2, 3, 4});
            assertThat(tensor.valueAt(0, 0)).isEqualTo(1.0);
            assertThat(tensor.valueAt(0, 1)).isEqualTo(2.0);
            assertThat(tensor.valueAt(1, 0)).isEqualTo(3.0);
            assertThat(tensor.valueAt(1, 1)).isEqualTo(4.0);
        }

        @Test
        void of_addresses_rank_three_coordinates_in_row_major_order() {
            double[] data = new double[24];
            for (int i = 0; i < data.length; i++) {
                data[i] = i;
            }
            var tensor = factory.of(new int[]{2, 3, 4}, data);
            assertThat(tensor.valueAt(0, 0, 0)).isZero();
            assertThat(tensor.valueAt(1, 0, 0)).isEqualTo(12.0);
            assertThat(tensor.valueAt(1, 2, 3)).isEqualTo(23.0);
        }

        @Test
        void of_rejects_data_length_mismatch() {
            assertThatThrownBy(() -> factory.of(new int[]{2, 2}, new double[]{1, 2, 3}))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("4")
                    .hasMessageContaining("3");
        }

        @Test
        void of_data_is_defensively_copied() {
            double[] data = {1, 2, 3, 4};
            var tensor = factory.of(new int[]{2, 2}, data);
            data[0] = 99.0;
            assertThat(tensor.valueAt(0, 0)).isEqualTo(1.0);
        }

        @Test
        void iota_counts_from_zero() {
            var tensor = factory.iota(4);
            assertThat(tensor.shape()).isEqualTo(Shape.of(4));
            assertThat(tensor.valueAt(0)).isZero();
            assertThat(tensor.valueAt(2)).isEqualTo(2.0);
            assertThat(tensor.valueAt(3)).isEqualTo(3.0);
        }
    }

    @Nested
    class Reshape {

        @Test
        void preserves_row_major_order() {
            var reshaped = factory.iota(6).reshape(2, 3);
            assertThat(reshaped.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(reshaped.valueAt(0, 0)).isZero();
            assertThat(reshaped.valueAt(1, 2)).isEqualTo(5.0);
        }

        @Test
        void rejects_size_mismatch_naming_both_sizes() {
            assertThatThrownBy(() -> factory.iota(6).reshape(2, 2))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("6")
                    .hasMessageContaining("4");
        }

        @Test
        void leaves_the_original_tensor_unchanged() {
            var original = factory.iota(6);
            original.reshape(2, 3);
            assertThat(original.shape()).isEqualTo(Shape.of(6));
            assertThat(original.valueAt(5)).isEqualTo(5.0);
        }
    }

    @Nested
    class Item {

        @Test
        void returns_the_scalar_of_a_size_one_tensor() {
            assertThat(factory.of(new int[]{1}, new double[]{5}).item()).isEqualTo(5.0);
        }

        @Test
        void returns_the_scalar_of_a_higher_rank_size_one_tensor() {
            assertThat(factory.of(new int[]{1, 1}, new double[]{9}).item()).isEqualTo(9.0);
        }

        @Test
        void throws_for_a_non_scalar_tensor_naming_the_shape() {
            assertThatThrownBy(() -> factory.of(new int[]{2, 2}, new double[]{1, 2, 3, 4}).item())
                    .isInstanceOf(IllegalStateException.class)
                    .hasMessageContaining("(2, 2)");
        }
    }

    @Nested
    class IsCloseTo {

        @Test
        void is_true_within_tolerance() {
            var a = factory.of(new int[]{2}, new double[]{1.0, 2.0});
            var b = factory.of(new int[]{2}, new double[]{1.0000001, 2.0000001});
            assertThat(a.isCloseTo(b, 1e-6)).isTrue();
        }

        @Test
        void is_false_outside_tolerance() {
            var a = factory.of(new int[]{2}, new double[]{1.0, 2.0});
            var b = factory.of(new int[]{2}, new double[]{1.0, 2.5});
            assertThat(a.isCloseTo(b, 1e-6)).isFalse();
        }

        @Test
        void is_false_for_different_shapes() {
            var a = factory.of(new int[]{2}, new double[]{1.0, 2.0});
            var b = factory.of(new int[]{1, 2}, new double[]{1.0, 2.0});
            assertThat(a.isCloseTo(b, 1e-6)).isFalse();
        }

        @Test
        void is_false_when_a_nan_is_compared_to_a_finite_value() {
            var a = factory.of(new int[]{2}, new double[]{1.0, Double.NaN});
            var b = factory.of(new int[]{2}, new double[]{1.0, 2.0});
            assertThat(a.isCloseTo(b, 1e-6)).isFalse();
        }

        @Test
        void is_true_for_matching_infinities() {
            var a = factory.of(new int[]{2}, new double[]{Double.POSITIVE_INFINITY, 1.0});
            var b = factory.of(new int[]{2}, new double[]{Double.POSITIVE_INFINITY, 1.0});
            assertThat(a.isCloseTo(b, 1e-6)).isTrue();
        }
    }
}
