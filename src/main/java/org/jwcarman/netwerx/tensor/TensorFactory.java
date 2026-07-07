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

}
