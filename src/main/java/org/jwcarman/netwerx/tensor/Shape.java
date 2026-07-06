package org.jwcarman.netwerx.tensor;

import java.util.Arrays;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * An immutable, row-major N-dimensional shape: the dimensions of a tensor together with the
 * row-major strides and total element count derived from them. Every tensor operation reasons
 * about shapes through this type, and every shape-related error message renders shapes via
 * {@link #toString()} (for example {@code (2, 3, 4)}).
 */
public final class Shape {

// ------------------------------ FIELDS ------------------------------

    private final int[] dimensions;
    private final int[] strides;
    private final long size;

// --------------------------- CONSTRUCTORS ---------------------------

    private Shape(int[] dimensions) {
        this.dimensions = dimensions;
        this.size = productOf(dimensions);
        if (size > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                    "Shape " + this + " has " + size
                            + " elements, which exceeds the maximum addressable size " + Integer.MAX_VALUE);
        }
        this.strides = rowMajorStrides(dimensions);
    }

// -------------------------- STATIC METHODS --------------------------

    /**
     * Creates a shape from the given dimensions. Every dimension must be strictly positive.
     *
     * @param dimensions the extent of each axis, from outermost to innermost
     * @return the shape
     * @throws IllegalArgumentException if no dimensions are given or any dimension is not positive
     */
    public static Shape of(int... dimensions) {
        if (dimensions.length == 0) {
            throw new IllegalArgumentException("A shape must have at least one dimension");
        }
        for (int axis = 0; axis < dimensions.length; axis++) {
            if (dimensions[axis] <= 0) {
                throw new IllegalArgumentException(
                        "Dimension at axis " + axis + " must be positive but was " + dimensions[axis]);
            }
        }
        return new Shape(dimensions.clone());
    }

    /**
     * Resolves the broadcast shape of two shapes using NumPy's rule: the shapes are right-aligned,
     * each pair of dimensions must be equal or one of them must be {@code 1}, and the result takes
     * the larger of each pair.
     *
     * @param left  the first shape
     * @param right the second shape
     * @return the broadcast shape
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    public static Shape broadcast(Shape left, Shape right) {
        int rank = Math.max(left.rank(), right.rank());
        int[] result = new int[rank];
        for (int i = 0; i < rank; i++) {
            int leftDim = dimensionFromRight(left.dimensions, i);
            int rightDim = dimensionFromRight(right.dimensions, i);
            if (leftDim == rightDim || leftDim == 1 || rightDim == 1) {
                result[rank - 1 - i] = Math.max(leftDim, rightDim);
            } else {
                throw new IllegalArgumentException(
                        "Shapes " + left + " and " + right + " are not broadcast-compatible");
            }
        }
        return new Shape(result);
    }

    private static int dimensionFromRight(int[] dimensions, int offsetFromRight) {
        int index = dimensions.length - 1 - offsetFromRight;
        return index >= 0 ? dimensions[index] : 1;
    }

    private static int[] rowMajorStrides(int[] dimensions) {
        int[] strides = new int[dimensions.length];
        int stride = 1;
        for (int axis = dimensions.length - 1; axis >= 0; axis--) {
            strides[axis] = stride;
            stride *= dimensions[axis];
        }
        return strides;
    }

    private static long productOf(int[] dimensions) {
        long product = 1L;
        for (int dimension : dimensions) {
            product *= dimension;
        }
        return product;
    }

// -------------------------- OTHER METHODS --------------------------

    /**
     * @return the number of axes
     */
    public int rank() {
        return dimensions.length;
    }

    /**
     * @return the total number of elements (the product of all dimensions)
     */
    public long size() {
        return size;
    }

    /**
     * @return a copy of the dimensions, from outermost to innermost
     */
    public int[] dimensions() {
        return dimensions.clone();
    }

    /**
     * @return a copy of the row-major strides
     */
    public int[] strides() {
        return strides.clone();
    }

    /**
     * Maps N-dimensional coordinates to the row-major offset into a flat buffer.
     *
     * @param coordinates one coordinate per axis
     * @return the flat offset
     * @throws IllegalArgumentException if the number of coordinates differs from the rank, or any
     *                                  coordinate is outside its axis bound
     */
    public int flatIndex(int... coordinates) {
        if (coordinates.length != dimensions.length) {
            throw new IllegalArgumentException(
                    "Expected " + dimensions.length + " coordinates for shape " + this
                            + " but got " + coordinates.length);
        }
        int offset = 0;
        for (int axis = 0; axis < coordinates.length; axis++) {
            int coordinate = coordinates[axis];
            if (coordinate < 0 || coordinate >= dimensions[axis]) {
                throw new IllegalArgumentException(
                        "Coordinate " + coordinate + " is out of range for axis " + axis
                                + " with bound " + dimensions[axis] + " in shape " + this);
            }
            offset += coordinate * strides[axis];
        }
        return offset;
    }

    @Override
    public boolean equals(Object other) {
        if (this == other) {
            return true;
        }
        return other instanceof Shape shape && Arrays.equals(dimensions, shape.dimensions);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(dimensions);
    }

    @Override
    public String toString() {
        return IntStream.of(dimensions)
                .mapToObj(Integer::toString)
                .collect(Collectors.joining(", ", "(", ")"));
    }

}
