package org.jwcarman.netwerx.tensor.nd;

import org.jwcarman.netwerx.tensor.Shape;
import org.jwcarman.netwerx.tensor.Tensor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;
import java.util.function.ToDoubleFunction;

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

// ------------------------- Comparison + select ----------------------

    @Override
    public NdArrayTensor greater(NdArrayTensor other) {
        return broadcastCombine(other, (x, y) -> x > y ? 1.0 : 0.0);
    }

    @Override
    public NdArrayTensor greaterEqual(NdArrayTensor other) {
        return broadcastCombine(other, (x, y) -> x >= y ? 1.0 : 0.0);
    }

    @Override
    public NdArrayTensor equal(NdArrayTensor other) {
        return broadcastCombine(other, (x, y) -> x == y ? 1.0 : 0.0);
    }

    @Override
    public NdArrayTensor where(NdArrayTensor ifTrue, NdArrayTensor ifFalse) {
        Shape resultShape = Shape.broadcast(Shape.broadcast(shape, ifTrue.shape), ifFalse.shape);
        int rank = resultShape.rank();
        int[] resultDims = resultShape.dimensions();
        int size = Math.toIntExact(resultShape.size());

        var mask = BroadcastAxes.of(shape, rank);
        var whenTrue = BroadcastAxes.of(ifTrue.shape, rank);
        var whenFalse = BroadcastAxes.of(ifFalse.shape, rank);

        double[] result = new double[size];
        int[] coords = new int[rank];
        for (int flat = 0; flat < size; flat++) {
            unravel(flat, resultDims, coords);
            boolean condition = data[mask.offset(coords)] != 0.0;
            result[flat] = condition
                    ? ifTrue.data[whenTrue.offset(coords)]
                    : ifFalse.data[whenFalse.offset(coords)];
        }
        return new NdArrayTensor(resultShape, result);
    }

// ------------------------- Axis reductions --------------------------

    @Override
    public NdArrayTensor sum(int axis, boolean keepDims) {
        return reduce(axis, keepDims, NdArrayTensor::sumOf);
    }

    @Override
    public NdArrayTensor mean(int axis, boolean keepDims) {
        return reduce(axis, keepDims, slice -> sumOf(slice) / slice.length);
    }

    @Override
    public NdArrayTensor max(int axis, boolean keepDims) {
        return reduce(axis, keepDims, NdArrayTensor::maxOf);
    }

    @Override
    public NdArrayTensor argMax(int axis, boolean keepDims) {
        return reduce(axis, keepDims, NdArrayTensor::argMaxOf);
    }

    @Override
    public NdArrayTensor variance(int axis, boolean keepDims) {
        return reduce(axis, keepDims, NdArrayTensor::varianceOf);
    }

    private static double sumOf(double[] slice) {
        double total = 0.0;
        for (double value : slice) {
            total += value;
        }
        return total;
    }

    private static double maxOf(double[] slice) {
        // Fold with Math.max so NaN propagates regardless of position (consistent with the
        // elementwise maximum op) and +0.0 is preferred over -0.0.
        double best = slice[0];
        for (int i = 1; i < slice.length; i++) {
            best = Math.max(best, slice[i]);
        }
        return best;
    }

    private static double argMaxOf(double[] slice) {
        int bestIndex = 0;
        double best = slice[0];
        for (int i = 1; i < slice.length; i++) {
            if (slice[i] > best) {
                best = slice[i];
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    private static double varianceOf(double[] slice) {
        double mean = sumOf(slice) / slice.length;
        double sumSquares = 0.0;
        for (double value : slice) {
            double delta = value - mean;
            sumSquares += delta * delta;
        }
        return sumSquares / slice.length;
    }

// ----------------------- Matrix multiplication ----------------------

    @Override
    public NdArrayTensor matmul(NdArrayTensor other) {
        // Assumes both operands are contiguous row-major (the within-matrix addressing below uses
        // trailing strides (k, 1) / (n, 1) implicitly). This holds because every NdArrayTensor is
        // contiguous by construction — the movement ops (permute/slice/...) materialize fresh
        // contiguous buffers rather than returning strided views.
        int[] aDims = shape.dimensions();
        int[] bDims = other.shape.dimensions();
        if (aDims.length < 2 || bDims.length < 2) {
            throw new IllegalArgumentException(
                    "matmul requires rank >= 2 operands (reshape to rank >= 2); got "
                            + shape + " and " + other.shape);
        }
        int m = aDims[aDims.length - 2];
        int k = aDims[aDims.length - 1];
        int n = bDims[bDims.length - 1];
        if (k != bDims[bDims.length - 2]) {
            throw new IllegalArgumentException(
                    "matmul inner dimensions do not match: " + shape + " and " + other.shape);
        }

        int[] aBatchDims = Arrays.copyOf(aDims, aDims.length - 2);
        int[] bBatchDims = Arrays.copyOf(bDims, bDims.length - 2);
        int[] batchDims = broadcastBatchDims(aBatchDims, bBatchDims, shape, other.shape);
        int batchRank = batchDims.length;

        int[] aStrides = shape.strides();
        int[] bStrides = other.shape.strides();
        var aBatch = new BroadcastAxes(
                aBatchDims, Arrays.copyOf(aStrides, aStrides.length - 2), batchRank - aBatchDims.length);
        var bBatch = new BroadcastAxes(
                bBatchDims, Arrays.copyOf(bStrides, bStrides.length - 2), batchRank - bBatchDims.length);

        int[] resultDims = Arrays.copyOf(batchDims, batchRank + 2);
        resultDims[batchRank] = m;
        resultDims[batchRank + 1] = n;
        Shape resultShape = Shape.of(resultDims);
        double[] result = new double[Math.toIntExact(resultShape.size())];
        // Computed after the Shape guard: resultShape.size() (a long, capped at Int.MAX) already
        // rejected any oversize product, so this int batch count cannot have overflowed.
        int batchCount = productOf(batchDims);

        int[] batchCoords = new int[batchRank];
        int resultMatrix = m * n;
        for (int batch = 0; batch < batchCount; batch++) {
            unravel(batch, batchDims, batchCoords);
            int aBase = aBatch.offset(batchCoords);
            int bBase = bBatch.offset(batchCoords);
            int resultBase = batch * resultMatrix;
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    double sum = 0.0;
                    for (int p = 0; p < k; p++) {
                        sum += data[aBase + i * k + p] * other.data[bBase + p * n + j];
                    }
                    result[resultBase + i * n + j] = sum;
                }
            }
        }
        return new NdArrayTensor(resultShape, result);
    }

    // Deliberately re-implements Shape.broadcast on raw dims rather than delegating: batch rank can
    // be 0 (rank-2 operands) and Shape.of rejects empty dims, so this path must not build a Shape.
    private static int[] broadcastBatchDims(int[] left, int[] right, Shape leftShape, Shape rightShape) {
        int rank = Math.max(left.length, right.length);
        int[] result = new int[rank];
        for (int i = 0; i < rank; i++) {
            int leftDim = i < left.length ? left[left.length - 1 - i] : 1;
            int rightDim = i < right.length ? right[right.length - 1 - i] : 1;
            if (leftDim == rightDim || leftDim == 1 || rightDim == 1) {
                result[rank - 1 - i] = Math.max(leftDim, rightDim);
            } else {
                throw new IllegalArgumentException(
                        "matmul batch dimensions are not broadcast-compatible: "
                                + leftShape + " and " + rightShape);
            }
        }
        return result;
    }

    private static int productOf(int[] dims) {
        int product = 1;
        for (int dim : dims) {
            product *= dim;
        }
        return product;
    }

// ----------------------- Shape / movement ops -----------------------
// All movement ops materialize a fresh contiguous row-major buffer (never a strided view), so the
// contiguity invariant every other op relies on (notably matmul) is preserved.

    @Override
    public NdArrayTensor permute(int... order) {
        int rank = shape.rank();
        validatePermutation(order, rank);
        int[] srcDims = shape.dimensions();
        int[] resultDims = new int[rank];
        for (int i = 0; i < rank; i++) {
            resultDims[i] = srcDims[order[i]];
        }
        Shape resultShape = Shape.of(resultDims);
        int size = Math.toIntExact(resultShape.size());
        double[] result = new double[size];
        int[] resultCoords = new int[rank];
        int[] srcCoords = new int[rank];
        for (int flat = 0; flat < size; flat++) {
            unravel(flat, resultDims, resultCoords);
            for (int i = 0; i < rank; i++) {
                srcCoords[order[i]] = resultCoords[i];
            }
            result[flat] = data[shape.flatIndex(srcCoords)];
        }
        return new NdArrayTensor(resultShape, result);
    }

    @Override
    public NdArrayTensor broadcastTo(int... targetDims) {
        Shape target = Shape.of(targetDims);
        int targetRank = target.rank();
        int[] srcDims = shape.dimensions();
        if (srcDims.length > targetRank || !broadcastsTo(srcDims, targetDims)) {
            throw new IllegalArgumentException("Cannot broadcast " + shape + " to " + target);
        }
        var reader = new BroadcastAxes(srcDims, shape.strides(), targetRank - srcDims.length);
        int size = Math.toIntExact(target.size());
        double[] result = new double[size];
        int[] coords = new int[targetRank];
        for (int flat = 0; flat < size; flat++) {
            unravel(flat, targetDims, coords);
            result[flat] = data[reader.offset(coords)];
        }
        return new NdArrayTensor(target, result);
    }

    @Override
    public NdArrayTensor slice(int axis, int start, int end) {
        int[] dims = shape.dimensions();
        validateAxis(axis, dims.length);
        if (start < 0 || start >= end || end > dims[axis]) {
            throw new IllegalArgumentException(
                    "slice range [" + start + ", " + end + ") is out of bounds for axis " + axis
                            + " of shape " + shape);
        }
        int[] resultDims = dims.clone();
        resultDims[axis] = end - start;
        Shape resultShape = Shape.of(resultDims);
        int size = Math.toIntExact(resultShape.size());
        double[] result = new double[size];
        int[] coords = new int[dims.length];
        for (int flat = 0; flat < size; flat++) {
            unravel(flat, resultDims, coords);
            coords[axis] += start;
            result[flat] = data[shape.flatIndex(coords)];
        }
        return new NdArrayTensor(resultShape, result);
    }

    @Override
    public NdArrayTensor pad(int axis, int before, int after) {
        int[] dims = shape.dimensions();
        validateAxis(axis, dims.length);
        if (before < 0 || after < 0) {
            throw new IllegalArgumentException(
                    "pad counts must be non-negative: before=" + before + ", after=" + after);
        }
        int[] resultDims = dims.clone();
        resultDims[axis] = dims[axis] + before + after;
        Shape resultShape = Shape.of(resultDims);
        double[] result = new double[Math.toIntExact(resultShape.size())];
        int srcSize = data.length;
        int[] coords = new int[dims.length];
        for (int flat = 0; flat < srcSize; flat++) {
            unravel(flat, dims, coords);
            coords[axis] += before;
            result[resultShape.flatIndex(coords)] = data[flat];
        }
        return new NdArrayTensor(resultShape, result);
    }

    @Override
    public NdArrayTensor concat(List<NdArrayTensor> parts, int axis) {
        List<NdArrayTensor> all = withThis(parts);
        int[] baseDims = shape.dimensions();
        validateAxis(axis, baseDims.length);
        int axisTotal = 0;
        for (NdArrayTensor part : all) {
            int[] dims = part.shape.dimensions();
            if (dims.length != baseDims.length) {
                throw new IllegalArgumentException("concat rank mismatch: " + shape + " and " + part.shape);
            }
            for (int a = 0; a < dims.length; a++) {
                if (a != axis && dims[a] != baseDims[a]) {
                    throw new IllegalArgumentException(
                            "concat dimension mismatch on axis " + a + ": " + shape + " and " + part.shape);
                }
            }
            axisTotal += dims[axis];
        }
        int[] resultDims = baseDims.clone();
        resultDims[axis] = axisTotal;
        Shape resultShape = Shape.of(resultDims);
        double[] result = new double[Math.toIntExact(resultShape.size())];
        int axisOffset = 0;
        for (NdArrayTensor part : all) {
            int[] dims = part.shape.dimensions();
            int[] coords = new int[dims.length];
            for (int flat = 0; flat < part.data.length; flat++) {
                unravel(flat, dims, coords);
                coords[axis] += axisOffset;
                result[resultShape.flatIndex(coords)] = part.data[flat];
            }
            axisOffset += dims[axis];
        }
        return new NdArrayTensor(resultShape, result);
    }

    @Override
    public NdArrayTensor stack(List<NdArrayTensor> parts, int axis) {
        List<NdArrayTensor> all = withThis(parts);
        int newRank = shape.rank() + 1;
        if (axis < 0 || axis >= newRank) {
            throw new IllegalArgumentException(
                    "Axis " + axis + " is out of range for stacking to rank " + newRank);
        }
        for (NdArrayTensor part : all) {
            if (!part.shape.equals(shape)) {
                throw new IllegalArgumentException(
                        "stack requires identical shapes: " + shape + " and " + part.shape);
            }
        }
        int[] baseDims = shape.dimensions();
        int[] resultDims = new int[newRank];
        int di = 0;
        for (int i = 0; i < newRank; i++) {
            resultDims[i] = (i == axis) ? all.size() : baseDims[di++];
        }
        Shape resultShape = Shape.of(resultDims);
        double[] result = new double[Math.toIntExact(resultShape.size())];
        int[] srcCoords = new int[baseDims.length];
        int[] resultCoords = new int[newRank];
        for (int idx = 0; idx < all.size(); idx++) {
            NdArrayTensor part = all.get(idx);
            for (int flat = 0; flat < part.data.length; flat++) {
                unravel(flat, baseDims, srcCoords);
                int si = 0;
                for (int i = 0; i < newRank; i++) {
                    resultCoords[i] = (i == axis) ? idx : srcCoords[si++];
                }
                result[resultShape.flatIndex(resultCoords)] = part.data[flat];
            }
        }
        return new NdArrayTensor(resultShape, result);
    }

    private List<NdArrayTensor> withThis(List<NdArrayTensor> parts) {
        List<NdArrayTensor> all = new ArrayList<>(parts.size() + 1);
        all.add(this);
        all.addAll(parts);
        return all;
    }

    private static void validateAxis(int axis, int rank) {
        if (axis < 0 || axis >= rank) {
            throw new IllegalArgumentException("Axis " + axis + " is out of range for rank " + rank);
        }
    }

    private static void validatePermutation(int[] order, int rank) {
        if (order.length != rank) {
            throw new IllegalArgumentException(
                    "permute order " + Arrays.toString(order) + " must have length " + rank);
        }
        boolean[] seen = new boolean[rank];
        for (int axis : order) {
            if (axis < 0 || axis >= rank || seen[axis]) {
                throw new IllegalArgumentException(
                        "permute order " + Arrays.toString(order) + " is not a permutation of 0.." + (rank - 1));
            }
            seen[axis] = true;
        }
    }

    private static boolean broadcastsTo(int[] srcDims, int[] targetDims) {
        for (int i = 0; i < srcDims.length; i++) {
            int src = srcDims[srcDims.length - 1 - i];
            int target = targetDims[targetDims.length - 1 - i];
            if (src != target && src != 1) {
                return false;
            }
        }
        return true;
    }

// ---------------------------- Indexing ------------------------------

    @Override
    public NdArrayTensor gather(NdArrayTensor indices, int axis) {
        int[] dims = shape.dimensions();
        validateAxis(axis, dims.length);
        int[] selectors = toIntIndices(indices);
        int[] resultDims = dims.clone();
        resultDims[axis] = selectors.length;
        Shape resultShape = Shape.of(resultDims);
        double[] result = new double[Math.toIntExact(resultShape.size())];
        int[] coords = new int[dims.length];
        for (int flat = 0; flat < result.length; flat++) {
            unravel(flat, resultDims, coords);
            coords[axis] = boundsChecked(selectors[coords[axis]], dims[axis], axis, "gather");
            result[flat] = data[shape.flatIndex(coords)];
        }
        return new NdArrayTensor(resultShape, result);
    }

    @Override
    public NdArrayTensor oneHot(int numClasses) {
        if (numClasses <= 0) {
            throw new IllegalArgumentException("numClasses must be positive but was " + numClasses);
        }
        int[] resultDims = Arrays.copyOf(shape.dimensions(), shape.rank() + 1);
        resultDims[shape.rank()] = numClasses;
        Shape resultShape = Shape.of(resultDims);
        double[] result = new double[Math.toIntExact(resultShape.size())];
        for (int flat = 0; flat < data.length; flat++) {
            int classIndex = intIndex(data[flat], "oneHot");
            if (classIndex < 0 || classIndex >= numClasses) {
                throw new IllegalArgumentException(
                        "oneHot class index " + classIndex + " is out of range for numClasses " + numClasses);
            }
            result[flat * numClasses + classIndex] = 1.0;
        }
        return new NdArrayTensor(resultShape, result);
    }

    @Override
    public NdArrayTensor scatter(NdArrayTensor indices, NdArrayTensor updates, int axis) {
        return scatterInto(indices, updates, axis, false);
    }

    @Override
    public NdArrayTensor scatterAdd(NdArrayTensor indices, NdArrayTensor updates, int axis) {
        return scatterInto(indices, updates, axis, true);
    }

    private NdArrayTensor scatterInto(NdArrayTensor indices, NdArrayTensor updates, int axis, boolean accumulate) {
        int[] dims = shape.dimensions();
        validateAxis(axis, dims.length);
        int[] selectors = toIntIndices(indices);
        int[] updateDims = updates.shape.dimensions();
        if (updateDims.length != dims.length) {
            throw new IllegalArgumentException(
                    "scatter updates " + updates.shape + " must have the same rank as base " + shape);
        }
        for (int a = 0; a < dims.length; a++) {
            int expected = a == axis ? selectors.length : dims[a];
            if (updateDims[a] != expected) {
                throw new IllegalArgumentException(
                        "scatter updates shape " + updates.shape + " does not fit base " + shape
                                + " with " + selectors.length + " indices on axis " + axis);
            }
        }
        double[] result = data.clone();
        int[] coords = new int[dims.length];
        for (int flat = 0; flat < updates.data.length; flat++) {
            unravel(flat, updateDims, coords);
            coords[axis] = boundsChecked(selectors[coords[axis]], dims[axis], axis, "scatter");
            int destination = shape.flatIndex(coords);
            if (accumulate) {
                result[destination] += updates.data[flat];
            } else {
                result[destination] = updates.data[flat];
            }
        }
        return new NdArrayTensor(shape, result);
    }

    private static int[] toIntIndices(NdArrayTensor indices) {
        if (indices.shape.rank() != 1) {
            throw new IllegalArgumentException("indices must be 1-D but was " + indices.shape);
        }
        int[] out = new int[indices.data.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = intIndex(indices.data[i], "index");
        }
        return out;
    }

    private static int intIndex(double value, String op) {
        // Reject non-integral / non-finite values rather than silently truncating (e.g. a NaN
        // leaking from an upstream bug would otherwise be absorbed as index 0).
        if (!Double.isFinite(value) || value != Math.rint(value)) {
            throw new IllegalArgumentException(op + " value must be an integer but was " + value);
        }
        return (int) value;
    }

    private static int boundsChecked(int index, int bound, int axis, String op) {
        if (index < 0 || index >= bound) {
            throw new IllegalArgumentException(
                    op + " index " + index + " is out of bounds for axis " + axis + " with bound " + bound);
        }
        return index;
    }

// ----------------------------- HELPERS ------------------------------

    private NdArrayTensor reduce(int axis, boolean keepDims, ToDoubleFunction<double[]> reducer) {
        int[] dims = shape.dimensions();
        if (axis < 0 || axis >= dims.length) {
            throw new IllegalArgumentException(
                    "Axis " + axis + " is out of range for shape " + shape + " of rank " + dims.length);
        }
        int axisLength = dims[axis];
        Shape resultShape = reducedShape(dims, axis, keepDims);
        int[] resultDims = resultShape.dimensions();
        int resultSize = Math.toIntExact(resultShape.size());

        double[] result = new double[resultSize];
        int[] outCoords = new int[resultShape.rank()];
        int[] fullCoords = new int[dims.length];
        // Reused per output cell; reducers must read it, not retain it.
        double[] slice = new double[axisLength];
        for (int flat = 0; flat < resultSize; flat++) {
            unravel(flat, resultDims, outCoords);
            spreadToFullCoords(outCoords, fullCoords, axis, keepDims);
            for (int i = 0; i < axisLength; i++) {
                fullCoords[axis] = i;
                slice[i] = data[shape.flatIndex(fullCoords)];
            }
            result[flat] = reducer.applyAsDouble(slice);
        }
        return new NdArrayTensor(resultShape, result);
    }

    private static Shape reducedShape(int[] dims, int axis, boolean keepDims) {
        if (keepDims) {
            int[] kept = dims.clone();
            kept[axis] = 1;
            return Shape.of(kept);
        }
        if (dims.length == 1) {
            // Reducing the only axis yields a scalar; Shape requires rank >= 1, so use (1).
            return Shape.of(1);
        }
        int[] dropped = new int[dims.length - 1];
        int di = 0;
        for (int i = 0; i < dims.length; i++) {
            if (i != axis) {
                dropped[di++] = dims[i];
            }
        }
        return Shape.of(dropped);
    }

    private static void spreadToFullCoords(int[] outCoords, int[] fullCoords, int axis, boolean keepDims) {
        if (keepDims) {
            // outCoords has the same rank as fullCoords; its axis slot is 0 and is overwritten below.
            System.arraycopy(outCoords, 0, fullCoords, 0, fullCoords.length);
            return;
        }
        int oi = 0;
        for (int fi = 0; fi < fullCoords.length; fi++) {
            if (fi != axis) {
                fullCoords[fi] = outCoords[oi++];
            }
        }
    }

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

        var left = BroadcastAxes.of(shape, rank);
        var right = BroadcastAxes.of(other.shape, rank);

        double[] result = new double[size];
        int[] coords = new int[rank];
        for (int flat = 0; flat < size; flat++) {
            unravel(flat, resultDims, coords);
            result[flat] = op.applyAsDouble(data[left.offset(coords)], other.data[right.offset(coords)]);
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

    /**
     * Maps a coordinate in a broadcast result shape back to the flat offset of one operand, applying
     * stride-0 semantics to size-1 axes and right-aligning operands of lower rank. A plain class
     * (not a record) so its internal {@code int[]} fields carry no misleading identity-equality.
     */
    private static final class BroadcastAxes {

        private final int[] dims;
        private final int[] strides;
        private final int rankDiff;

        private BroadcastAxes(int[] dims, int[] strides, int rankDiff) {
            this.dims = dims;
            this.strides = strides;
            this.rankDiff = rankDiff;
        }

        static BroadcastAxes of(Shape operand, int resultRank) {
            int[] dims = operand.dimensions();
            return new BroadcastAxes(dims, operand.strides(), resultRank - dims.length);
        }

        int offset(int[] resultCoords) {
            int offset = 0;
            for (int axis = 0; axis < dims.length; axis++) {
                if (dims[axis] != 1) {
                    offset += resultCoords[axis + rankDiff] * strides[axis];
                }
            }
            return offset;
        }
    }

}
