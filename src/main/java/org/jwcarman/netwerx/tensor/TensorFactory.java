package org.jwcarman.netwerx.tensor;

/**
 * Creates tensors of a particular backend type. This is the creation seam that keeps backend
 * selection out of the numerical code: callers depend on {@code TensorFactory<T>} and never name a
 * concrete backend.
 *
 * @param <T> the concrete tensor type produced by this factory
 */
public interface TensorFactory<T extends Tensor<T>> {

    /**
     * Creates a tensor of the given shape with every element zero.
     *
     * @param shape the dimensions
     * @return the tensor
     */
    T zeros(int... shape);

    /**
     * Creates a tensor of the given shape with every element set to {@code value}.
     *
     * @param value the fill value
     * @param shape the dimensions
     * @return the tensor
     */
    T filled(double value, int... shape);

    /**
     * Creates a tensor of the given shape from row-major data.
     *
     * @param shape         the dimensions
     * @param rowMajorData  the elements in row-major order; its length must equal the shape's size
     * @return the tensor
     * @throws IllegalArgumentException if the data length differs from the shape's element count
     */
    T of(int[] shape, double[] rowMajorData);

    /**
     * Creates a one-dimensional tensor holding {@code 0, 1, ..., length - 1}.
     *
     * @param length the number of elements
     * @return the tensor
     */
    T iota(int length);

    /**
     * Creates a tensor of random values drawn from a distribution, reproducibly seeded. The same
     * distribution, seed, and shape produce identical data within a given JVM/JDK version (the
     * normal draw depends on the platform's Gaussian algorithm, which is not pinned across JDK
     * releases).
     *
     * @param distribution the distribution to sample
     * @param seed         the seed making the draw reproducible
     * @param shape        the dimensions
     * @return the random tensor
     */
    T random(Distribution distribution, long seed, int... shape);

    /**
     * Creates a tensor of independent Bernoulli draws, reproducibly seeded: each element is
     * {@code 1.0} with probability {@code probability} and {@code 0.0} otherwise. The mask source for
     * dropout.
     *
     * @param probability the probability of a {@code 1.0}, in {@code [0, 1]}
     * @param seed        the seed making the draw reproducible
     * @param shape       the dimensions
     * @return the {0.0, 1.0} tensor
     * @throws IllegalArgumentException if {@code probability} is outside {@code [0, 1]}
     */
    T bernoulli(double probability, long seed, int... shape);

}
