package org.jwcarman.netwerx.tensor;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * The backend-agnostic contract every {@link Tensor} implementation must satisfy: the semantic laws
 * of the op-groups (broadcasting, elementwise inverses, reduction axis correctness, matmul
 * associativity, scatter-add accumulation) and the always-on validation/error-message guarantees.
 *
 * <p>A backend proves conformance by subclassing this and returning its {@link TensorFactory} from
 * {@link #factory()}. These laws are asserted against <em>any</em> backend, not just the reference
 * one, so this suite is the acceptance test for every future backend (EJML, Vector API, DJL, ...).</p>
 *
 * @param <T> the concrete tensor type under test
 */
@DisplayNameGeneration(ReplaceUnderscores.class)
public abstract class TensorContract<T extends Tensor<T>> {

    /**
     * @return the factory for the backend under test
     */
    protected abstract TensorFactory<T> factory();

    private T of(int[] shape, double... data) {
        return factory().of(shape, data);
    }

    private void assertClose(T actual, T expected) {
        assertThat(actual.isCloseTo(expected, 1e-9))
                .as("expected tensors to be close")
                .isTrue();
    }

    @Nested
    class Broadcasting_law {

        @Test
        void a_row_vector_broadcasts_across_the_rows_of_a_matrix() {
            var matrix = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var row = of(new int[]{3}, 10, 20, 30);
            var sum = matrix.add(row);
            assertThat(sum.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(sum.valueAt(0, 0)).isEqualTo(11.0);
            assertThat(sum.valueAt(1, 2)).isEqualTo(36.0);
        }
    }

    @Nested
    class Elementwise_inverse_law {

        @Test
        void exp_then_log_is_the_identity_on_positive_inputs() {
            var t = of(new int[]{4}, 0.5, 1.0, 2.0, 10.0);
            assertClose(t.log().exp(), t);
        }
    }

    @Nested
    class Reduction_law {

        @Test
        void reducing_the_middle_axis_of_a_rank_three_tensor_is_correct() {
            double[] data = new double[24];
            for (int i = 0; i < data.length; i++) {
                data[i] = i;
            }
            var reduced = of(new int[]{2, 3, 4}, data).sum(1, false);
            assertThat(reduced.shape()).isEqualTo(Shape.of(2, 4));
            assertThat(reduced.valueAt(0, 0)).isEqualTo(12.0);   // 0 + 4 + 8
            assertThat(reduced.valueAt(1, 3)).isEqualTo(57.0);   // 15 + 19 + 23
        }
    }

    @Nested
    class Matmul_law {

        @Test
        void matrix_multiplication_is_associative_on_conformable_shapes() {
            var a = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var b = of(new int[]{3, 4}, 1, 0, 2, 1, 0, 3, 1, 2, 4, 1, 0, 1);
            var c = of(new int[]{4, 2}, 2, 1, 0, 3, 1, 1, 2, 0);
            assertClose(a.matmul(b).matmul(c), a.matmul(b.matmul(c)));
        }
    }

    @Nested
    class Scatter_add_law {

        @Test
        void scatter_add_accumulates_on_repeated_indices() {
            var base = factory().zeros(3, 2);
            var indices = of(new int[]{2}, 0, 0);
            var updates = of(new int[]{2, 2}, 1, 1, 2, 2);
            var scattered = base.scatterAdd(indices, updates, 0);
            assertThat(scattered.valueAt(0, 0)).isEqualTo(3.0);   // 1 + 2
            assertThat(scattered.valueAt(0, 1)).isEqualTo(3.0);
            assertThat(scattered.valueAt(1, 0)).isZero();
        }
    }

    @Nested
    class Validation_contract {

        @Test
        void incompatible_broadcast_shapes_throw_naming_both_shapes() {
            var a = of(new int[]{3}, 1, 2, 3);
            var b = of(new int[]{4}, 1, 2, 3, 4);
            assertThatThrownBy(() -> a.add(b))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("(3)")
                    .hasMessageContaining("(4)");
        }

        @Test
        void an_out_of_range_reduction_axis_throws_naming_the_axis() {
            assertThatThrownBy(() -> of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6).sum(5, false))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("5");
        }

        @Test
        void matmul_rejects_a_rank_one_operand() {
            var vector = of(new int[]{3}, 1, 2, 3);
            var matrix = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            assertThatThrownBy(() -> vector.matmul(matrix))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("reshape");
        }

        @Test
        void matmul_inner_dimension_mismatch_throws_naming_both_shapes() {
            var a = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var b = of(new int[]{4, 2}, 1, 2, 3, 4, 5, 6, 7, 8);
            assertThatThrownBy(() -> a.matmul(b))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("(2, 3)")
                    .hasMessageContaining("(4, 2)");
        }

        @Test
        void a_gather_index_out_of_range_throws() {
            var source = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            var indices = of(new int[]{1}, 5);
            assertThatThrownBy(() -> source.gather(indices, 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }
}
