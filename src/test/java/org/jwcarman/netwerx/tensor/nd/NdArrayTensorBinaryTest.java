package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorBinaryTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    private NdArrayTensor of(int[] shape, double... data) {
        return factory.of(shape, data);
    }

    @Nested
    class SameShapeElementwise {

        private final NdArrayTensor a = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
        private final NdArrayTensor b = of(new int[]{2, 3}, 10, 20, 30, 40, 50, 60);

        @Test
        void add_sums_corresponding_elements() {
            var sum = a.add(b);
            assertThat(sum.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(sum.valueAt(0, 0)).isEqualTo(11.0);
            assertThat(sum.valueAt(1, 2)).isEqualTo(66.0);
        }

        @Test
        void subtract_takes_the_difference() {
            assertThat(b.subtract(a).valueAt(1, 2)).isEqualTo(54.0);
        }

        @Test
        void multiply_takes_the_product() {
            assertThat(a.multiply(b).valueAt(0, 1)).isEqualTo(40.0);
        }

        @Test
        void divide_takes_the_quotient() {
            assertThat(b.divide(a).valueAt(0, 0)).isEqualTo(10.0);
        }

        @Test
        void maximum_selects_the_larger_element() {
            var x = of(new int[]{3}, 1, 5, 3);
            var y = of(new int[]{3}, 4, 2, 3);
            assertThat(x.maximum(y).valueAt(0)).isEqualTo(4.0);
            assertThat(x.maximum(y).valueAt(1)).isEqualTo(5.0);
            assertThat(x.maximum(y).valueAt(2)).isEqualTo(3.0);
        }

        @Test
        void minimum_selects_the_smaller_element() {
            var x = of(new int[]{3}, 1, 5, 3);
            var y = of(new int[]{3}, 4, 2, 3);
            assertThat(x.minimum(y).valueAt(0)).isEqualTo(1.0);
            assertThat(x.minimum(y).valueAt(1)).isEqualTo(2.0);
        }
    }

    @Nested
    class Broadcasting {

        @Test
        void broadcasts_a_row_vector_across_rows() {
            var matrix = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var row = of(new int[]{3}, 10, 20, 30);
            var sum = matrix.add(row);
            assertThat(sum.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(sum.valueAt(0, 0)).isEqualTo(11.0);
            assertThat(sum.valueAt(0, 2)).isEqualTo(33.0);
            assertThat(sum.valueAt(1, 0)).isEqualTo(14.0);
            assertThat(sum.valueAt(1, 2)).isEqualTo(36.0);
        }

        @Test
        void forms_an_outer_product_pattern_from_column_and_row() {
            var column = of(new int[]{2, 1}, 2, 3);
            var row = of(new int[]{1, 3}, 10, 20, 30);
            var product = column.multiply(row);
            assertThat(product.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(product.valueAt(0, 0)).isEqualTo(20.0);
            assertThat(product.valueAt(0, 2)).isEqualTo(60.0);
            assertThat(product.valueAt(1, 0)).isEqualTo(30.0);
            assertThat(product.valueAt(1, 2)).isEqualTo(90.0);
        }

        @Test
        void broadcasts_a_scalar_operand() {
            var matrix = of(new int[]{2, 2}, 1, 2, 3, 4);
            var scalar = of(new int[]{1}, 5);
            assertThat(matrix.add(scalar).valueAt(1, 1)).isEqualTo(9.0);
        }

        @Test
        void broadcasts_across_three_dimensions_with_an_interior_size_one_axis() {
            var a = of(new int[]{2, 1, 3}, 1, 2, 3, 4, 5, 6);
            var b = of(new int[]{4, 3}, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120);
            var product = a.multiply(b);
            assertThat(product.shape()).isEqualTo(Shape.of(2, 4, 3));
            // result(i, j, k) = a(i, 0, k) * b(j, k)
            assertThat(product.valueAt(0, 0, 0)).isEqualTo(10.0);   // 1 * 10
            assertThat(product.valueAt(1, 2, 1)).isEqualTo(400.0);  // 5 * 80
            assertThat(product.valueAt(0, 3, 2)).isEqualTo(360.0);  // 3 * 120
        }

        @Test
        void preserves_orientation_when_the_left_operand_is_broadcast() {
            var row = of(new int[]{3}, 10, 20, 30);
            var matrix = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var difference = row.subtract(matrix);
            assertThat(difference.shape()).isEqualTo(Shape.of(2, 3));
            // result(i, k) = row[k] - matrix(i, k)
            assertThat(difference.valueAt(0, 0)).isEqualTo(9.0);    // 10 - 1
            assertThat(difference.valueAt(1, 2)).isEqualTo(24.0);   // 30 - 6
        }

        @Test
        void propagates_ieee_results_on_divide_by_zero() {
            var numerators = of(new int[]{3}, 1, -1, 0);
            var zeros = of(new int[]{3}, 0, 0, 0);
            var quotient = numerators.divide(zeros);
            assertThat(quotient.valueAt(0)).isEqualTo(Double.POSITIVE_INFINITY);
            assertThat(quotient.valueAt(1)).isEqualTo(Double.NEGATIVE_INFINITY);
            assertThat(quotient.valueAt(2)).isNaN();
        }

        @Test
        void rejects_incompatible_shapes_naming_both() {
            var x = of(new int[]{3}, 1, 2, 3);
            var y = of(new int[]{4}, 1, 2, 3, 4);
            assertThatThrownBy(() -> x.add(y))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("(3)")
                    .hasMessageContaining("(4)");
        }
    }

    @Nested
    class Immutability {

        @Test
        void binary_ops_do_not_mutate_either_operand() {
            var a = of(new int[]{3}, 1, 2, 3);
            var b = of(new int[]{3}, 4, 5, 6);
            a.add(b);
            assertThat(a.isCloseTo(of(new int[]{3}, 1, 2, 3), 0.0)).isTrue();
            assertThat(b.isCloseTo(of(new int[]{3}, 4, 5, 6), 0.0)).isTrue();
        }
    }
}
