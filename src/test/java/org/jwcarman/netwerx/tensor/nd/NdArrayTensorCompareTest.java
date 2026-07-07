package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorCompareTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    private NdArrayTensor of(int[] shape, double... data) {
        return factory.of(shape, data);
    }

    private NdArrayTensor vector(double... data) {
        return factory.of(new int[]{data.length}, data);
    }

    @Nested
    class Greater {

        @Test
        void yields_one_where_strictly_greater_and_zero_otherwise() {
            var result = vector(1, 5, 3).greater(vector(2, 2, 2));
            assertThat(result.valueAt(0)).isZero();
            assertThat(result.valueAt(1)).isEqualTo(1.0);
            assertThat(result.valueAt(2)).isEqualTo(1.0);
        }

        @Test
        void is_zero_on_equality() {
            assertThat(vector(2).greater(vector(2)).item()).isZero();
        }

        @Test
        void broadcasts_the_operand() {
            var result = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6).greater(vector(3, 3, 3));
            assertThat(result.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(result.valueAt(0, 2)).isZero();   // 3 > 3 is false
            assertThat(result.valueAt(1, 0)).isEqualTo(1.0);  // 4 > 3
        }
    }

    @Nested
    class GreaterEqual {

        @Test
        void yields_one_where_greater_or_equal() {
            var result = vector(1, 2, 3).greaterEqual(vector(2, 2, 2));
            assertThat(result.valueAt(0)).isZero();
            assertThat(result.valueAt(1)).isEqualTo(1.0);
            assertThat(result.valueAt(2)).isEqualTo(1.0);
        }
    }

    @Nested
    class Equal {

        @Test
        void uses_exact_equality() {
            var result = vector(1, 2, 3).equal(vector(1, 0, 3));
            assertThat(result.valueAt(0)).isEqualTo(1.0);
            assertThat(result.valueAt(1)).isZero();
            assertThat(result.valueAt(2)).isEqualTo(1.0);
        }

        @Test
        void treats_negative_and_positive_zero_as_equal() {
            assertThat(vector(-0.0).equal(vector(0.0)).item()).isEqualTo(1.0);
        }

        @Test
        void treats_nan_as_equal_to_nothing() {
            assertThat(vector(Double.NaN).equal(vector(Double.NaN)).item()).isZero();
        }
    }

    @Nested
    class Where {

        @Test
        void selects_from_two_operands_by_the_mask() {
            var mask = vector(1, 0, 1);
            var ifTrue = vector(10, 20, 30);
            var ifFalse = vector(-1, -2, -3);
            var result = mask.where(ifTrue, ifFalse);
            assertThat(result.valueAt(0)).isEqualTo(10.0);
            assertThat(result.valueAt(1)).isEqualTo(-2.0);
            assertThat(result.valueAt(2)).isEqualTo(30.0);
        }

        @Test
        void treats_any_nonzero_mask_value_as_true() {
            var mask = vector(0.5, 0.0, -3.0);
            var result = mask.where(vector(1, 1, 1), vector(0, 0, 0));
            assertThat(result.valueAt(0)).isEqualTo(1.0);
            assertThat(result.valueAt(1)).isZero();
            assertThat(result.valueAt(2)).isEqualTo(1.0);
        }

        @Test
        void broadcasts_a_row_mask_over_a_matrix() {
            var mask = vector(1, 0, 1);
            var ifTrue = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var ifFalse = of(new int[]{2, 3}, 10, 20, 30, 40, 50, 60);
            var result = mask.where(ifTrue, ifFalse);
            assertThat(result.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(result.valueAt(0, 0)).isEqualTo(1.0);   // mask col 0 true
            assertThat(result.valueAt(0, 1)).isEqualTo(20.0);  // mask col 1 false
            assertThat(result.valueAt(1, 2)).isEqualTo(6.0);   // mask col 2 true
        }

        @Test
        void co_broadcasts_three_differently_shaped_operands() {
            var mask = vector(1, 0, 1);                        // (3)
            var ifTrue = of(new int[]{2, 1}, 10, 20);          // (2,1)
            var ifFalse = of(new int[]{1, 3}, -1, -2, -3);     // (1,3)
            var result = mask.where(ifTrue, ifFalse);
            assertThat(result.shape()).isEqualTo(Shape.of(2, 3));
            // result(i, k) = mask[k] != 0 ? ifTrue(i, 0) : ifFalse(0, k)
            assertThat(result.valueAt(0, 0)).isEqualTo(10.0);
            assertThat(result.valueAt(0, 1)).isEqualTo(-2.0);
            assertThat(result.valueAt(0, 2)).isEqualTo(10.0);
            assertThat(result.valueAt(1, 0)).isEqualTo(20.0);
            assertThat(result.valueAt(1, 1)).isEqualTo(-2.0);
            assertThat(result.valueAt(1, 2)).isEqualTo(20.0);
        }

        @Test
        void does_not_mutate_any_of_its_three_operands() {
            var mask = vector(1, 0, 1);
            var ifTrue = vector(10, 20, 30);
            var ifFalse = vector(-1, -2, -3);
            mask.where(ifTrue, ifFalse);
            assertThat(mask.isCloseTo(vector(1, 0, 1), 0.0)).isTrue();
            assertThat(ifTrue.isCloseTo(vector(10, 20, 30), 0.0)).isTrue();
            assertThat(ifFalse.isCloseTo(vector(-1, -2, -3), 0.0)).isTrue();
        }

        @Test
        void rejects_incompatible_shapes() {
            var mask = vector(1, 0);
            var ifTrue = vector(1, 2, 3);
            var ifFalse = vector(4, 5, 6);
            assertThatThrownBy(() -> mask.where(ifTrue, ifFalse))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Composition {

        @Test
        void greater_then_where_implements_relu() {
            var x = vector(-2, 3, -1, 5);
            var zero = vector(0, 0, 0, 0);
            var relu = x.greater(zero).where(x, zero);
            assertThat(relu.valueAt(0)).isZero();
            assertThat(relu.valueAt(1)).isEqualTo(3.0);
            assertThat(relu.valueAt(2)).isZero();
            assertThat(relu.valueAt(3)).isEqualTo(5.0);
        }
    }
}
