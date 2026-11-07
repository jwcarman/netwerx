package org.jwcarman.netwerx.tensor.nd;

import org.jwcarman.netwerx.tensor.TensorContract;
import org.jwcarman.netwerx.tensor.TensorFactory;

/**
 * Runs the backend-agnostic {@link TensorContract} against the reference {@link NdArrayTensor}
 * backend.
 */
class NdArrayTensorContractTest extends TensorContract<NdArrayTensor> {

    @Override
    protected TensorFactory<NdArrayTensor> factory() {
        return new NdArrayTensorFactory();
    }
}
