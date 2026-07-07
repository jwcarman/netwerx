package org.jwcarman.netwerx.tensor.nd;

import org.ejml.simple.SimpleMatrix;
import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import java.util.Random;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorMatmulTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    private NdArrayTensor of(int[] shape, double... data) {
        return factory.of(shape, data);
    }

    @Nested
    class Rank2 {

        @Test
        void multiplies_two_matrices_by_hand() {
            var a = of(new int[]{2, 2}, 1, 2, 3, 4);
            var b = of(new int[]{2, 2}, 5, 6, 7, 8);
            var product = a.matmul(b);
            assertThat(product.shape()).isEqualTo(Shape.of(2, 2));
            assertThat(product.valueAt(0, 0)).isEqualTo(19.0);   // 1*5 + 2*7
            assertThat(product.valueAt(0, 1)).isEqualTo(22.0);   // 1*6 + 2*8
            assertThat(product.valueAt(1, 0)).isEqualTo(43.0);   // 3*5 + 4*7
            assertThat(product.valueAt(1, 1)).isEqualTo(50.0);   // 3*6 + 4*8
        }

        @Test
        void agrees_with_ejml_across_random_sizes() {
            var random = new Random(20260706L);
            int[][] sizes = {{1, 1, 1}, {2, 3, 4}, {5, 5, 5}, {7, 2, 9}, {3, 8, 1}};
            for (int[] size : sizes) {
                int m = size[0];
                int k = size[1];
                int n = size[2];
                double[] aData = randomData(random, m * k);
                double[] bData = randomData(random, k * n);
                var a = of(new int[]{m, k}, aData);
                var b = of(new int[]{k, n}, bData);
                var product = a.matmul(b);

                var expected = new SimpleMatrix(m, k, true, aData)
                        .mult(new SimpleMatrix(k, n, true, bData));
                assertThat(product.shape()).isEqualTo(Shape.of(m, n));
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < n; j++) {
                        assertThat(product.valueAt(i, j))
                                .as("(%d,%d) of %dx%d * %dx%d", i, j, m, k, k, n)
                                .isCloseTo(expected.get(i, j), within(1e-9));
                    }
                }
            }
        }
    }

    @Nested
    class Batched {

        @Test
        void multiplies_each_matrix_in_the_batch() {
            var random = new Random(11L);
            int batch = 4;
            int m = 2;
            int k = 3;
            int n = 5;
            double[] aData = randomData(random, batch * m * k);
            double[] bData = randomData(random, batch * k * n);
            var product = of(new int[]{batch, m, k}, aData).matmul(of(new int[]{batch, k, n}, bData));
            assertThat(product.shape()).isEqualTo(Shape.of(batch, m, n));

            for (int b = 0; b < batch; b++) {
                var aSlice = new SimpleMatrix(m, k, true, sliceOf(aData, b * m * k, m * k));
                var bSlice = new SimpleMatrix(k, n, true, sliceOf(bData, b * k * n, k * n));
                var expected = aSlice.mult(bSlice);
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < n; j++) {
                        assertThat(product.valueAt(b, i, j)).isCloseTo(expected.get(i, j), within(1e-9));
                    }
                }
            }
        }

        @Test
        void broadcasts_a_singleton_batch_against_a_full_batch() {
            var a = of(new int[]{1, 2, 3}, 1, 2, 3, 4, 5, 6);
            var random = new Random(7L);
            double[] bData = randomData(random, 4 * 3 * 5);
            var product = a.matmul(of(new int[]{4, 3, 5}, bData));
            assertThat(product.shape()).isEqualTo(Shape.of(4, 2, 5));

            var aSlice = new SimpleMatrix(2, 3, true, 1, 2, 3, 4, 5, 6);
            for (int b = 0; b < 4; b++) {
                var expected = aSlice.mult(new SimpleMatrix(3, 5, true, sliceOf(bData, b * 15, 15)));
                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 5; j++) {
                        assertThat(product.valueAt(b, i, j)).isCloseTo(expected.get(i, j), within(1e-9));
                    }
                }
            }
        }

        @Test
        void broadcasts_a_full_batch_against_a_singleton_batch() {
            // B-side singleton (rankDiff still 0, but tests rightDim == 1 in broadcastBatchDims)
            var random = new Random(31L);
            double[] aData = randomData(random, 4 * 2 * 3);
            double[] bData = randomData(random, 1 * 3 * 5);
            var product = of(new int[]{4, 2, 3}, aData).matmul(of(new int[]{1, 3, 5}, bData));
            assertThat(product.shape()).isEqualTo(Shape.of(4, 2, 5));

            var bSlice = new SimpleMatrix(3, 5, true, bData);
            for (int b = 0; b < 4; b++) {
                var expected = new SimpleMatrix(2, 3, true, sliceOf(aData, b * 6, 6)).mult(bSlice);
                assertBatchMatches(product, b, 2, 5, expected);
            }
        }

        @Test
        void multiplies_a_rank_two_matrix_against_a_batched_operand() {
            // A has fewer batch axes than B: rankDiff = 1 for A. (2,3) . (4,3,5) -> (4,2,5)
            var a = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var random = new Random(99L);
            double[] bData = randomData(random, 4 * 3 * 5);
            var product = a.matmul(of(new int[]{4, 3, 5}, bData));
            assertThat(product.shape()).isEqualTo(Shape.of(4, 2, 5));

            var aSlice = new SimpleMatrix(2, 3, true, 1, 2, 3, 4, 5, 6);
            for (int b = 0; b < 4; b++) {
                var expected = aSlice.mult(new SimpleMatrix(3, 5, true, sliceOf(bData, b * 15, 15)));
                assertBatchMatches(product, b, 2, 5, expected);
            }
        }

        @Test
        void multiplies_across_two_batch_axes() {
            // rank-4 both sides: (2,3,2,3) . (2,3,3,4) -> (2,3,2,4)
            var random = new Random(123L);
            int outer = 2;
            int inner = 3;
            int m = 2;
            int k = 3;
            int n = 4;
            double[] aData = randomData(random, outer * inner * m * k);
            double[] bData = randomData(random, outer * inner * k * n);
            var product = of(new int[]{outer, inner, m, k}, aData)
                    .matmul(of(new int[]{outer, inner, k, n}, bData));
            assertThat(product.shape()).isEqualTo(Shape.of(outer, inner, m, n));

            for (int o = 0; o < outer; o++) {
                for (int in = 0; in < inner; in++) {
                    int batchIndex = o * inner + in;
                    var expected = new SimpleMatrix(m, k, true, sliceOf(aData, batchIndex * m * k, m * k))
                            .mult(new SimpleMatrix(k, n, true, sliceOf(bData, batchIndex * k * n, k * n)));
                    for (int i = 0; i < m; i++) {
                        for (int j = 0; j < n; j++) {
                            assertThat(product.valueAt(o, in, i, j))
                                    .isCloseTo(expected.get(i, j), within(1e-9));
                        }
                    }
                }
            }
        }
    }

    @Nested
    class Validation {

        @Test
        void rejects_a_rank_one_operand_with_a_reshape_hint() {
            var vector = of(new int[]{3}, 1, 2, 3);
            var matrix = of(new int[]{3, 2}, 1, 2, 3, 4, 5, 6);
            assertThatThrownBy(() -> vector.matmul(matrix))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("reshape");
        }

        @Test
        void rejects_inner_dimension_mismatch_naming_both_shapes() {
            var a = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var b = of(new int[]{4, 2}, 1, 2, 3, 4, 5, 6, 7, 8);
            assertThatThrownBy(() -> a.matmul(b))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("(2, 3)")
                    .hasMessageContaining("(4, 2)");
        }

        @Test
        void rejects_incompatible_batch_dimensions_naming_both_shapes() {
            var a = of(new int[]{2, 2, 3}, new double[12]);
            var b = of(new int[]{3, 3, 4}, new double[36]);
            assertThatThrownBy(() -> a.matmul(b))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("(2, 2, 3)")
                    .hasMessageContaining("(3, 3, 4)");
        }
    }

    private void assertBatchMatches(NdArrayTensor product, int batch, int rows, int cols, SimpleMatrix expected) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                assertThat(product.valueAt(batch, i, j)).isCloseTo(expected.get(i, j), within(1e-9));
            }
        }
    }

    private static double[] randomData(Random random, int length) {
        double[] data = new double[length];
        for (int i = 0; i < length; i++) {
            data[i] = random.nextDouble() * 2.0 - 1.0;
        }
        return data;
    }

    private static double[] sliceOf(double[] data, int from, int length) {
        double[] slice = new double[length];
        System.arraycopy(data, from, slice, 0, length);
        return slice;
    }
}
