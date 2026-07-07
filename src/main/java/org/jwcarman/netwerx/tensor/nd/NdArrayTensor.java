package org.jwcarman.netwerx.tensor.nd;

import org.jwcarman.netwerx.tensor.Shape;
import org.jwcarman.netwerx.tensor.Tensor;

import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;

/**
 * The dependency-free reference {@link Tensor} backend: a row-major {@code double[]} flat buffer
 * paired with a {@link Shape}. It implements every primitive op with plain, easily-audited Java so
 * it can serve as the correctness oracle that faster backends are validated against.
 *
 * <p>Instances are immutable: operations never mutate the buffer, so structural views such as
 * {@link #reshape(int...)} can safely share it.</p>
 */
public final class NdArrayTensor implements Tensor<NdArrayTensor> {

// ------------------------------ FIELDS ------------------------------

    private final Shape shape;
    private final double[] data;

// --------------------------- CONSTRUCTORS ---------------------------

    NdArrayTensor(Shape shape, double[] data) {
        if (data.length != shape.size()) {
            throw new IllegalArgumentException(
                    "Shape " + shape + " requires " + shape.size() + " elements but got " + data.length);
        }
        this.shape = shape;
        this.data = data;
    }

// -------------------------- OTHER METHODS ---------------------------

    @Override
    public Shape shape() {
        return shape;
    }

    @Override
    public NdArrayTensor reshape(int... dimensions) {
        Shape newShape = Shape.of(dimensions);
        if (newShape.size() != shape.size()) {
            throw new IllegalArgumentException(
                    "Cannot reshape " + shape + " (" + shape.size() + " elements) to " + newShape
                            + " (" + newShape.size() + " elements)");
        }
        return new NdArrayTensor(newShape, data);
    }

    @Override
    public double valueAt(int... coordinates) {
        return data[shape.flatIndex(coordinates)];
    }

    @Override
    public double item() {
        if (shape.size() != 1L) {
            throw new IllegalStateException(
                    "item() requires a single-element tensor but shape " + shape + " has " + shape.size());
        }
        return data[0];
    }

    @Override
    public boolean isCloseTo(NdArrayTensor other, double tolerance) {
        if (!shape.equals(other.shape)) {
            return false;
        }
        for (int i = 0; i < data.length; i++) {
            double a = data[i];
            double b = other.data[i];
            // Double.compare pins exact matches (including NaN==NaN and +Inf==+Inf); the tolerance
            // check is written as !(<=) so that any NaN difference counts as NOT close.
            if (Double.compare(a, b) != 0 && !(Math.abs(a - b) <= tolerance)) {
                return false;
            }
        }
        return true;
    }

// ----------------------- Elementwise unary ops ----------------------

    @Override
    public NdArrayTensor negate() {
        return map(x -> -x);
    }

    @Override
    public NdArrayTensor exp() {
        return map(Math::exp);
    }

    @Override
    public NdArrayTensor log() {
        return map(Math::log);
    }

    @Override
    public NdArrayTensor sqrt() {
        return map(Math::sqrt);
    }

    @Override
    public NdArrayTensor abs() {
        return map(Math::abs);
    }

    @Override
    public NdArrayTensor reciprocal() {
        return map(x -> 1.0 / x);
    }

    @Override
    public NdArrayTensor pow(double exponent) {
        return map(x -> Math.pow(x, exponent));
    }

    @Override
    public NdArrayTensor plus(double scalar) {
        return map(x -> x + scalar);
    }

    @Override
    public NdArrayTensor times(double scalar) {
        return map(x -> x * scalar);
    }

// ---------------------- Elementwise binary ops ----------------------

    @Override
    public NdArrayTensor add(NdArrayTensor other) {
        return broadcastCombine(other, Double::sum);
    }

    @Override
    public NdArrayTensor subtract(NdArrayTensor other) {
        return broadcastCombine(other, (x, y) -> x - y);
    }

    @Override
    public NdArrayTensor multiply(NdArrayTensor other) {
        return broadcastCombine(other, (x, y) -> x * y);
    }

    @Override
    public NdArrayTensor divide(NdArrayTensor other) {
        return broadcastCombine(other, (x, y) -> x / y);
    }

    @Override
    public NdArrayTensor maximum(NdArrayTensor other) {
        return broadcastCombine(other, Math::max);
    }

    @Override
    public NdArrayTensor minimum(NdArrayTensor other) {
        return broadcastCombine(other, Math::min);
    }

// ----------------------------- HELPERS ------------------------------

    private NdArrayTensor map(DoubleUnaryOperator op) {
        double[] result = new double[data.length];
        for (int i = 0; i < data.length; i++) {
            result[i] = op.applyAsDouble(data[i]);
        }
        return new NdArrayTensor(shape, result);
    }

    private NdArrayTensor broadcastCombine(NdArrayTensor other, DoubleBinaryOperator op) {
        Shape resultShape = Shape.broadcast(shape, other.shape);
        int rank = resultShape.rank();
        int[] resultDims = resultShape.dimensions();
        int size = Math.toIntExact(resultShape.size());

        int[] leftDims = shape.dimensions();
        int[] leftStrides = shape.strides();
        int leftRankDiff = rank - leftDims.length;

        int[] rightDims = other.shape.dimensions();
        int[] rightStrides = other.shape.strides();
        int rightRankDiff = rank - rightDims.length;

        double[] result = new double[size];
        int[] coords = new int[rank];
        for (int flat = 0; flat < size; flat++) {
            unravel(flat, resultDims, coords);
            int leftOffset = broadcastOffset(coords, leftDims, leftStrides, leftRankDiff);
            int rightOffset = broadcastOffset(coords, rightDims, rightStrides, rightRankDiff);
            result[flat] = op.applyAsDouble(data[leftOffset], other.data[rightOffset]);
        }
        return new NdArrayTensor(resultShape, result);
    }

    private static void unravel(int flat, int[] dims, int[] coords) {
        int remainder = flat;
        for (int axis = dims.length - 1; axis >= 0; axis--) {
            coords[axis] = remainder % dims[axis];
            remainder /= dims[axis];
        }
    }

    private static int broadcastOffset(int[] resultCoords, int[] dims, int[] strides, int rankDiff) {
        int offset = 0;
        for (int axis = 0; axis < dims.length; axis++) {
            // A size-1 axis is broadcast: it always reads index 0 (stride contributes nothing).
            if (dims[axis] != 1) {
                offset += resultCoords[axis + rankDiff] * strides[axis];
            }
        }
        return offset;
    }

}
