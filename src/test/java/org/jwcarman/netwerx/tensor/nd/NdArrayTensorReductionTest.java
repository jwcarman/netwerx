package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorReductionTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    private NdArrayTensor of(int[] shape, double... data) {
        return factory.of(shape, data);
    }

    private NdArrayTensor matrix() {
        return of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
    }

    @Nested
    class Sum {

        @Test
        void reduces_a_row_axis_keeping_dims() {
            var summed = matrix().sum(1, true);
            assertThat(summed.shape()).isEqualTo(Shape.of(2, 1));
            assertThat(summed.valueAt(0, 0)).isEqualTo(6.0);
            assertThat(summed.valueAt(1, 0)).isEqualTo(15.0);
        }

        @Test
        void reduces_a_row_axis_dropping_dims() {
            var summed = matrix().sum(1, false);
            assertThat(summed.shape()).isEqualTo(Shape.of(2));
            assertThat(summed.valueAt(0)).isEqualTo(6.0);
            assertThat(summed.valueAt(1)).isEqualTo(15.0);
        }

        @Test
        void reduces_a_column_axis() {
            var summed = matrix().sum(0, false);
            assertThat(summed.shape()).isEqualTo(Shape.of(3));
            assertThat(summed.valueAt(0)).isEqualTo(5.0);
            assertThat(summed.valueAt(2)).isEqualTo(9.0);
        }

        @Test
        void reduces_the_middle_axis_of_a_rank_three_tensor() {
            double[] data = new double[24];
            for (int i = 0; i < data.length; i++) {
                data[i] = i;
            }
            var reduced = factory.of(new int[]{2, 3, 4}, data).sum(1, false);
            assertThat(reduced.shape()).isEqualTo(Shape.of(2, 4));
            assertThat(reduced.valueAt(0, 0)).isEqualTo(12.0);   // 0 + 4 + 8
            assertThat(reduced.valueAt(1, 3)).isEqualTo(57.0);   // 15 + 19 + 23
        }

        @Test
        void keeps_the_reduced_middle_axis_of_a_rank_three_tensor() {
            double[] data = new double[24];
            for (int i = 0; i < data.length; i++) {
                data[i] = i;
            }
            var reduced = factory.of(new int[]{2, 3, 4}, data).sum(1, true);
            assertThat(reduced.shape()).isEqualTo(Shape.of(2, 1, 4));
            assertThat(reduced.valueAt(0, 0, 0)).isEqualTo(12.0);
            assertThat(reduced.valueAt(1, 0, 3)).isEqualTo(57.0);
        }

        @Test
        void reducing_the_only_axis_of_a_vector_yields_a_size_one_tensor() {
            var summed = of(new int[]{3}, 1, 2, 3).sum(0, false);
            assertThat(summed.shape()).isEqualTo(Shape.of(1));
            assertThat(summed.item()).isEqualTo(6.0);
        }
    }

    @Nested
    class Mean {

        @Test
        void averages_along_the_axis() {
            var mean = matrix().mean(1, false);
            assertThat(mean.valueAt(0)).isEqualTo(2.0);
            assertThat(mean.valueAt(1)).isEqualTo(5.0);
        }

        @Test
        void keeps_the_reduced_axis_when_requested() {
            var mean = matrix().mean(0, true);
            assertThat(mean.shape()).isEqualTo(Shape.of(1, 3));
            assertThat(mean.valueAt(0, 0)).isEqualTo(2.5);   // (1 + 4) / 2
            assertThat(mean.valueAt(0, 2)).isEqualTo(4.5);   // (3 + 6) / 2
        }
    }

    @Nested
    class Max {

        @Test
        void selects_the_largest_along_the_axis() {
            var max = matrix().max(1, false);
            assertThat(max.valueAt(0)).isEqualTo(3.0);
            assertThat(max.valueAt(1)).isEqualTo(6.0);
        }

        @Test
        void propagates_nan_regardless_of_position() {
            assertThat(of(new int[]{2}, Double.NaN, 5).max(0, false).item()).isNaN();
            assertThat(of(new int[]{2}, 5, Double.NaN).max(0, false).item()).isNaN();
        }
    }

    @Nested
    class ArgMax {

        @Test
        void returns_the_index_of_the_maximum_as_a_double() {
            var t = of(new int[]{2, 3}, 1, 5, 3, 4, 2, 6);
            var argMax = t.argMax(1, false);
            assertThat(argMax.valueAt(0)).isEqualTo(1.0);
            assertThat(argMax.valueAt(1)).isEqualTo(2.0);
        }

        @Test
        void returns_the_first_index_on_ties() {
            var t = of(new int[]{1, 3}, 7, 7, 3);
            assertThat(t.argMax(1, false).item()).isZero();
        }
    }

    @Nested
    class Variance {

        @Test
        void matches_population_variance() {
            // rows {1,2,3} and {4,5,6}: mean 2 and 5, variance ((1)+0+(1))/3 = 2/3 each
            var variance = matrix().variance(1, false);
            assertThat(variance.valueAt(0)).isCloseTo(2.0 / 3.0, within(1e-12));
            assertThat(variance.valueAt(1)).isCloseTo(2.0 / 3.0, within(1e-12));
        }
    }

    @Nested
    class Validation {

        @Test
        void rejects_an_out_of_range_axis_naming_axis_and_rank() {
            assertThatThrownBy(() -> matrix().sum(2, false))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("Axis 2")
                    .hasMessageContaining("rank 2");
        }

        @Test
        void rejects_a_negative_axis() {
            assertThatThrownBy(() -> matrix().sum(-1, false))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("Axis -1");
        }
    }

    @Nested
    class MinComposition {

        @Test
        void min_is_expressible_as_negate_max_negate() {
            var min = matrix().negate().max(1, false).negate();
            assertThat(min.valueAt(0)).isEqualTo(1.0);
            assertThat(min.valueAt(1)).isEqualTo(4.0);
        }
    }
}
