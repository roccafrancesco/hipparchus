/*
 * Licensed to the Hipparchus project under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The Hipparchus project licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.hipparchus.linear;

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.util.MathUtils;

/**
 * Sparse LDL decomposer for symmetric quasi-definite matrices.
 * <p>Reuses symbolic analysis and workspace for an unchanged CSC structure.
 * Returned solvers have independent numerical factors. Decomposition calls
 * are serialized; input matrices must not be modified concurrently.</p>
 * @since 5.1
 */
public class SparseQuasiDefiniteLDLDecomposer implements MatrixDecomposer {

    /** Whether the input stores only the upper triangle of a symmetric matrix. */
    private final boolean upperTriangle;
    /** Matrix associated with the cached symbolic analysis. */
    private CompressedSparseColumnMatrix previousMatrix;
    /** Structural version associated with the cached analysis. */
    private long previousVersion;
    /** Symbolic analysis and numerical workspace. */
    private SparseQuasiDefiniteLDLDecomposition symbolic;

    /** Create a decomposer for fully stored symmetric matrices. */
    public SparseQuasiDefiniteLDLDecomposer() {
        this(false);
    }

    /**
     * Create a decomposer for a specified symmetric storage convention.
     * @param upperTriangle if true, require the upper triangle of a symmetric
     * matrix and solve the symmetric system represented by that triangle;
     * otherwise require symmetric input. CSC inputs must contain the
     * structural diagonal in every column
     */
    public SparseQuasiDefiniteLDLDecomposer(final boolean upperTriangle) {
        this.upperTriangle = upperTriangle;
    }

    /** {@inheritDoc} */
    @Override
    public synchronized SparseQuasiDefiniteLDLDecomposition.Factorization decompose(final RealMatrix matrix) {
        MathUtils.checkNotNull(matrix);
        if (!matrix.isSquare()) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NON_SQUARE_MATRIX,
                                                   matrix.getRowDimension(), matrix.getColumnDimension());
        }
        if (matrix instanceof CompressedSparseColumnMatrix csc) {
            final CompressedSparseColumnMatrix upper = upperTriangle ? csc :
                    SparseQuasiDefiniteLDLDecomposition.extractUpperTriangle(csc);
            final long version = csc.getStructureVersion();
            if (csc != previousMatrix || version != previousVersion) {
                symbolic = analyze(upper);
                previousMatrix = csc;
                previousVersion = version;
            }
            return symbolic.factor(upper);
        }
        final CompressedSparseColumnMatrix upper = toUpperTriangle(matrix);
        return analyze(upper).factor(upper);
    }

    /**
     * Refactor numerical values for the same upper-triangular CSC structure.
     * The caller guarantees that {@code matrix} is the previously analyzed
     * matrix and that its sparsity pattern has not changed.
     * @param matrix matrix with unchanged structural pattern
     * @return independent numerical factorization
     */
    public synchronized SparseQuasiDefiniteLDLDecomposition.Factorization
            refactorUnchangedStructure(final CompressedSparseColumnMatrix matrix) {
        return symbolic.factor(matrix);
    }

    /**
     * Update one factorization using the current entries of the last analyzed CSC matrix.
     * The caller must have exclusive access to the factors during the update.
     * If numerical factorization fails, the factors cannot be used until a successful update.
     * @param matrix previously analyzed matrix with unchanged structure
     * @param factors numerical factors from the same symbolic analysis
     * @throws MathIllegalArgumentException if the matrix or factors are incompatible
     * or the numerical factorization fails
     */
    public synchronized void refactorInPlace(final CompressedSparseColumnMatrix matrix,
                                             final SparseQuasiDefiniteLDLDecomposition.Factorization factors) {
        MathUtils.checkNotNull(factors);
        if (symbolic == null || matrix != previousMatrix || matrix.getStructureVersion() != previousVersion) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Expected the analyzed matrix with unchanged structure");
        }
        symbolic.refactorInPlace(upperTriangle ? matrix :
                SparseQuasiDefiniteLDLDecomposition.extractUpperTriangle(matrix), factors);
    }

    /**
     * Analyze a symmetric upper-triangular sparsity pattern.
     * @param upper upper triangle of the matrix
     * @return symbolic decomposition
     */
    private static SparseQuasiDefiniteLDLDecomposition analyze(final CompressedSparseColumnMatrix upper) {
        return SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(upper,
                ApproximateMinimumDegreeOrdering.order(upper));
    }

    /**
     * Convert a matrix to canonical upper-triangular CSC storage.
     * @param matrix square input matrix
     * @return upper triangle, including its structural diagonal
     */
    private CompressedSparseColumnMatrix toUpperTriangle(final RealMatrix matrix) {
        final int n = matrix.getRowDimension();
        final int[] pointers = new int[n + 1];
        for (int j = 0; j < n; ++j) {
            int count = 1;
            for (int i = 0; i < j; ++i) {
                final double value = matrix.getEntry(i, j);
                final double opposite = matrix.getEntry(j, i);
                if (opposite != (upperTriangle ? 0.0 : value)) {
                    throw new MathIllegalArgumentException(LocalizedCoreFormats.NON_SYMMETRIC_MATRIX,
                                                           i, j, 0.0);
                }
                if (value != 0.0) {
                    ++count;
                }
            }
            pointers[j + 1] = Math.addExact(pointers[j], count);
        }
        final int[] indices = new int[pointers[n]];
        final double[] values = new double[pointers[n]];
        for (int j = 0; j < n; ++j) {
            int p = pointers[j];
            for (int i = 0; i <= j; ++i) {
                final double value = matrix.getEntry(i, j);
                if (i == j || value != 0.0) {
                    indices[p] = i;
                    values[p++] = value;
                }
            }
        }
        return new CompressedSparseColumnMatrix(n, n, pointers, indices, values);
    }
}
