package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import static org.assertj.core.api.Assertions.assertThat;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorUnaryTest {

    private static final double TOL = 1e-12;

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    private NdArrayTensor tensor(double... values) {
        return factory.of(new int[]{values.length}, values);
    }

    private void assertClose(NdArrayTensor actual, NdArrayTensor expected) {
        assertThat(actual.isCloseTo(expected, TOL))
                .as("expected %s to be close to %s", describe(actual), describe(expected))
                .isTrue();
    }

    private String describe(NdArrayTensor t) {
        int size = (int) t.shape().size();
        NdArrayTensor flat = t.reshape(size);
        var sb = new StringBuilder(t.shape().toString()).append('[');
        for (int i = 0; i < size; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(flat.valueAt(i));
        }
        return sb.append(']').toString();
    }

    @Nested
    class Negate {

        @Test
        void flips_the_sign_of_each_element() {
            assertClose(tensor(1, -2, 3).negate(), tensor(-1, 2, -3));
        }

        @Test
        void applied_twice_is_the_identity() {
            var t = tensor(1, -2, 3);
            assertClose(t.negate().negate(), t);
        }
    }

    @Nested
    class ExpAndLog {

        @Test
        void exp_of_zero_is_one() {
            assertThat(tensor(0).exp().item()).isEqualTo(1.0);
        }

        @Test
        void log_then_exp_is_identity_on_positive_inputs() {
            var t = tensor(0.5, 1.0, 2.0, 10.0);
            assertThat(t.log().exp().isCloseTo(t, 1e-9)).isTrue();
        }
    }

    @Nested
    class Sqrt {

        @Test
        void computes_the_square_root() {
            assertClose(tensor(4, 9, 16).sqrt(), tensor(2, 3, 4));
        }
    }

    @Nested
    class Abs {

        @Test
        void removes_the_sign() {
            assertClose(tensor(-3, 3, -0.5).abs(), tensor(3, 3, 0.5));
        }
    }

    @Nested
    class Reciprocal {

        @Test
        void inverts_each_element() {
            assertClose(tensor(2, 4, 0.5).reciprocal(), tensor(0.5, 0.25, 2));
        }
    }

    @Nested
    class Pow {

        @Test
        void squares_with_exponent_two() {
            assertClose(tensor(2, 3, 4).pow(2), tensor(4, 9, 16));
        }

        @Test
        void computes_roots_with_fractional_exponent() {
            assertClose(tensor(4, 9).pow(0.5), tensor(2, 3));
        }
    }

    @Nested
    class Plus {

        @Test
        void adds_a_scalar_to_each_element() {
            assertClose(tensor(1, 2, 3).plus(10), tensor(11, 12, 13));
        }
    }

    @Nested
    class Times {

        @Test
        void scales_each_element() {
            assertClose(tensor(1, 2, 3).times(2), tensor(2, 4, 6));
        }
    }

    @Nested
    class ShapePreservation {

        @Test
        void every_unary_op_preserves_the_shape() {
            var t = factory.of(new int[]{2, 3}, new double[]{1, 2, 3, 4, 5, 6});
            assertThat(t.negate().shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.exp().shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.log().shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.sqrt().shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.abs().shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.reciprocal().shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.pow(2).shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.plus(1).shape()).isEqualTo(Shape.of(2, 3));
            assertThat(t.times(2).shape()).isEqualTo(Shape.of(2, 3));
        }

        @Test
        void operates_elementwise_on_a_rank_two_tensor() {
            var negated = factory.of(new int[]{2, 2}, new double[]{1, -2, 3, -4}).negate();
            assertThat(negated.valueAt(0, 0)).isEqualTo(-1.0);
            assertThat(negated.valueAt(0, 1)).isEqualTo(2.0);
            assertThat(negated.valueAt(1, 1)).isEqualTo(4.0);
        }
    }

    @Nested
    class Immutability {

        @Test
        void ops_do_not_mutate_the_receiver() {
            var t = tensor(1, -2, 3);
            t.negate();
            t.exp();
            t.times(5);
            assertClose(t, tensor(1, -2, 3));
        }

        @Test
        void an_op_on_a_reshaped_view_leaves_the_original_untouched() {
            var original = factory.of(new int[]{2, 2}, new double[]{1, 2, 3, 4});
            original.reshape(4).negate();
            assertClose(original, factory.of(new int[]{2, 2}, new double[]{1, 2, 3, 4}));
        }
    }

    @Nested
    class IeeeEdgeCases {

        @Test
        void log_of_zero_is_negative_infinity() {
            assertThat(tensor(0).log().item()).isEqualTo(Double.NEGATIVE_INFINITY);
        }

        @Test
        void log_of_a_negative_value_is_nan() {
            assertThat(tensor(-2).log().item()).isNaN();
        }

        @Test
        void sqrt_of_a_negative_value_is_nan() {
            assertThat(tensor(-1).sqrt().item()).isNaN();
        }

        @Test
        void reciprocal_of_zero_is_positive_infinity() {
            assertThat(tensor(0).reciprocal().item()).isEqualTo(Double.POSITIVE_INFINITY);
        }
    }
}
