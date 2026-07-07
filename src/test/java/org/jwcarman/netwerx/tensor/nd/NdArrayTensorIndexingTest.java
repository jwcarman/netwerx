package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorIndexingTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    private NdArrayTensor of(int[] shape, double... data) {
        return factory.of(shape, data);
    }

    private NdArrayTensor indices(double... data) {
        return factory.of(new int[]{data.length}, data);
    }

    @Nested
    class Gather {

        @Test
        void selects_rows_along_axis_zero() {
            var source = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            var gathered = source.gather(indices(0, 2), 0);
            assertThat(gathered.shape()).isEqualTo(Shape.of(2, 2));
            assertThat(gathered.valueAt(0, 0)).isEqualTo(1.0);
            assertThat(gathered.valueAt(0, 1)).isEqualTo(2.0);
            assertThat(gathered.valueAt(1, 0)).isEqualTo(5.0);
            assertThat(gathered.valueAt(1, 1)).isEqualTo(6.0);
        }

        @Test
        void selects_columns_along_axis_one() {
            var source = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var gathered = source.gather(indices(2, 0), 1);
            assertThat(gathered.shape()).isEqualTo(Shape.of(2, 2));
            assertThat(gathered.valueAt(0, 0)).isEqualTo(3.0);
            assertThat(gathered.valueAt(0, 1)).isEqualTo(1.0);
            assertThat(gathered.valueAt(1, 0)).isEqualTo(6.0);
            assertThat(gathered.valueAt(1, 1)).isEqualTo(4.0);
        }

        @Test
        void rejects_an_index_out_of_range_naming_the_bound() {
            var source = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            assertThatThrownBy(() -> source.gather(indices(5), 0))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("index 5")
                    .hasMessageContaining("bound 3");
        }

        @Test
        void rejects_a_non_integral_index() {
            var source = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            assertThatThrownBy(() -> source.gather(indices(1.5), 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_a_nan_index() {
            var source = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            assertThatThrownBy(() -> source.gather(indices(Double.NaN), 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_indices_that_are_not_one_dimensional() {
            var source = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            var badIndices = of(new int[]{1, 1}, 0);
            assertThatThrownBy(() -> source.gather(badIndices, 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class OneHot {

        @Test
        void encodes_class_indices_as_rows() {
            var oneHot = indices(0, 2).oneHot(3);
            assertThat(oneHot.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(oneHot.valueAt(0, 0)).isEqualTo(1.0);
            assertThat(oneHot.valueAt(0, 1)).isZero();
            assertThat(oneHot.valueAt(0, 2)).isZero();
            assertThat(oneHot.valueAt(1, 2)).isEqualTo(1.0);
            assertThat(oneHot.valueAt(1, 0)).isZero();
        }

        @Test
        void encodes_a_rank_two_source_into_a_trailing_axis() {
            var oneHot = of(new int[]{2, 2}, 0, 1, 2, 0).oneHot(3);
            assertThat(oneHot.shape()).isEqualTo(Shape.of(2, 2, 3));
            assertThat(oneHot.valueAt(0, 0, 0)).isEqualTo(1.0);   // class 0
            assertThat(oneHot.valueAt(0, 1, 1)).isEqualTo(1.0);   // class 1
            assertThat(oneHot.valueAt(1, 0, 2)).isEqualTo(1.0);   // class 2
            assertThat(oneHot.valueAt(1, 1, 0)).isEqualTo(1.0);   // class 0
            assertThat(oneHot.valueAt(1, 0, 0)).isZero();
        }

        @Test
        void rejects_a_class_index_out_of_range() {
            assertThatThrownBy(() -> indices(0, 5).oneHot(3))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_a_non_positive_number_of_classes() {
            assertThatThrownBy(() -> indices(0, 1).oneHot(0))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Scatter {

        @Test
        void writes_updates_at_the_indexed_slices() {
            var base = factory.zeros(3, 2);
            var updates = of(new int[]{2, 2}, 1, 1, 2, 2);
            var scattered = base.scatter(indices(2, 0), updates, 0);
            assertThat(scattered.shape()).isEqualTo(Shape.of(3, 2));
            assertThat(scattered.valueAt(2, 0)).isEqualTo(1.0);   // updates row 0 -> index 2
            assertThat(scattered.valueAt(0, 0)).isEqualTo(2.0);   // updates row 1 -> index 0
            assertThat(scattered.valueAt(1, 0)).isZero();
        }

        @Test
        void last_write_wins_on_repeated_indices() {
            var base = factory.zeros(3, 2);
            var updates = of(new int[]{2, 2}, 1, 1, 2, 2);
            var scattered = base.scatter(indices(0, 0), updates, 0);
            assertThat(scattered.valueAt(0, 0)).isEqualTo(2.0);   // second update overwrites
        }

        @Test
        void writes_along_a_non_zero_axis() {
            var base = factory.zeros(2, 3);
            var updates = of(new int[]{2, 2}, 1, 1, 2, 2);
            var scattered = base.scatter(indices(2, 0), updates, 1);
            assertThat(scattered.shape()).isEqualTo(Shape.of(2, 3));
            // dest(i, k) = updates(i, j) where indices[j] == k
            assertThat(scattered.valueAt(0, 2)).isEqualTo(1.0);   // updates(0,0) -> index 2
            assertThat(scattered.valueAt(0, 0)).isEqualTo(1.0);   // updates(0,1) -> index 0
            assertThat(scattered.valueAt(1, 2)).isEqualTo(2.0);   // updates(1,0) -> index 2
            assertThat(scattered.valueAt(1, 0)).isEqualTo(2.0);   // updates(1,1) -> index 0
            assertThat(scattered.valueAt(0, 1)).isZero();
        }

        @Test
        void rejects_updates_that_do_not_fit_the_indices() {
            var base = factory.zeros(3, 2);
            var updates = of(new int[]{3, 2}, 1, 1, 2, 2, 3, 3);   // axis-0 extent 3 != 2 indices
            assertThatThrownBy(() -> base.scatter(indices(0, 1), updates, 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void does_not_mutate_the_base() {
            var base = factory.zeros(3, 2);
            base.scatter(indices(0), of(new int[]{1, 2}, 9, 9), 0);
            assertThat(base.valueAt(0, 0)).isZero();
        }
    }

    @Nested
    class ScatterAdd {

        @Test
        void accumulates_on_repeated_indices() {
            var base = factory.zeros(3, 2);
            var updates = of(new int[]{2, 2}, 1, 1, 2, 2);
            var scattered = base.scatterAdd(indices(0, 0), updates, 0);
            assertThat(scattered.valueAt(0, 0)).isEqualTo(3.0);   // 1 + 2
            assertThat(scattered.valueAt(0, 1)).isEqualTo(3.0);
            assertThat(scattered.valueAt(1, 0)).isZero();
        }

        @Test
        void adds_to_the_existing_base_values() {
            var base = factory.filled(10.0, 2, 2);
            var scattered = base.scatterAdd(indices(1), of(new int[]{1, 2}, 5, 5), 0);
            assertThat(scattered.valueAt(1, 0)).isEqualTo(15.0);
            assertThat(scattered.valueAt(0, 0)).isEqualTo(10.0);
        }

        @Test
        void does_not_mutate_the_base() {
            var base = factory.filled(10.0, 2, 2);
            base.scatterAdd(indices(1), of(new int[]{1, 2}, 5, 5), 0);
            assertThat(base.valueAt(1, 0)).isEqualTo(10.0);
        }
    }
}
