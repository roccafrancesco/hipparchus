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

/*
 * Sparse LDL factorization adapted from QDLDL v0.1.7 (OSQP project),
 * https://github.com/osqp/qdldl, licensed under Apache License, Version 2.0.
 * QDLDL contributors include Paul Goulart, Bartolomeo Stellato and Goran Banjac.
 */

package org.hipparchus.linear;

import java.util.Arrays;

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.exception.MathIllegalStateException;
import org.hipparchus.util.MathUtils;

/**
 * Sparse unpivoted LDL factorization for symmetric quasi-definite systems.
 * <p>Uses the CSC upper triangle and an elimination tree. Symbolic analysis
 * is reusable for an unchanged sparsity pattern. Optional symmetric
 * permutation is applied and undone when solving.</p>
 * <p>The kernels follow QDLDL v0.1.7 and T. A. Davis, Algorithm 849,
 * ACM Trans. Math. Softw. 31(4), 2005. No pivoting or regularization is
 * performed. General indefinite matrices may require pivoting.</p>
 * @since 5.1
 */
public final class SparseQuasiDefiniteLDLDecomposition {

    /** Matrix order. */
    private final int n;
    /** Original input column offsets, for pattern validation. */
    private final int[] originalAp;
    /** Original input row indices. */
    private final int[] originalAi;
    /** Initial numerical factorization (null for a symbolic-only analysis). */
    private final Factorization initial;
    /** CSC pointers of the permuted input upper triangle. */
    private final int[] ap;
    /** CSC row indices of the permuted input upper triangle. */
    private final int[] ai;
    /** Mapping from original CSC value positions to permuted positions. */
    private final int[] valueMap;
    /** Permutation: permuted index to original index; null means identity. */
    private final int[] permutation;
    /** Elimination tree. */
    private final int[] parent;
    /** CSC column pointers of the strictly lower triangular factor. */
    private final int[] lp;
    /** Permuted numerical coefficients. */
    private final double[] ax;
    /** Sparse accumulator for numerical factorization. */
    private final double[] y;
    /** Next insertion position in each factor column. */
    private final int[] next;
    /** Fixed row indices of L in column-compressed storage. */
    private final int[] factorRows;
    /** Offsets of precomputed elimination patterns for each numerical row. */
    private final int[] rowPatternPointers;
    /** Precomputed elimination patterns in numerical visitation order. */
    private final int[] rowPatterns;

    /**
     * Analyze and factor a fully stored symmetric CSC matrix in natural order.
     * Both triangles must be present and agree exactly (implicit zeros count
     * as zeros). Use {@link #fromUpperTriangle(CompressedSparseColumnMatrix, int[])}
     * for a matrix assembled with only its upper triangle.
     * @param matrix symmetric matrix
     */
    public SparseQuasiDefiniteLDLDecomposition(final CompressedSparseColumnMatrix matrix) {
        this(matrix, null);
    }

    /**
     * Analyze and factor a fully stored symmetric CSC matrix.
     * @param matrix symmetric matrix
     * @param order optional permutation, new index to original index
     */
    public SparseQuasiDefiniteLDLDecomposition(final CompressedSparseColumnMatrix matrix,
                                                final int[] order) {
        this(extractUpperTriangle(matrix), order, true);
    }

    /**
     * Analyze and factor a symmetric matrix supplied as its upper triangle.
     * A structural diagonal entry is required in every column. Lower-triangular
     * entries, including explicitly stored zeros, are rejected.
     * @param upper upper triangular CSC representation
     * @param order optional permutation, new index to original index
     * @return decomposition with an initial numerical factorization
     */
    public static SparseQuasiDefiniteLDLDecomposition fromUpperTriangle(
            final CompressedSparseColumnMatrix upper, final int[] order) {
        return new SparseQuasiDefiniteLDLDecomposition(upper, order, true);
    }

    /**
     * Analyze the pattern without computing numerical factors.
     * @param upper upper triangular CSC representation
     * @param order optional permutation, new index to original index
     * @return symbolic decomposition
     */
    static SparseQuasiDefiniteLDLDecomposition analyzeUpperTriangle(
            final CompressedSparseColumnMatrix upper, final int[] order) {
        return new SparseQuasiDefiniteLDLDecomposition(upper, order, false);
    }

    /** Internal entry point for symbolic analysis and optional factorization. */
    private SparseQuasiDefiniteLDLDecomposition(final CompressedSparseColumnMatrix upper,
                                                 final int[] order, final boolean numeric) {
        this(checkSquare(upper).getColumnPointers(), upper.getRowIndices(), order,
             numeric ? upper.getValues() : null);
    }

    /** Analyze the upper-triangular structure, and optionally factor it. */
    private SparseQuasiDefiniteLDLDecomposition(final int[] columnPointers,
                                                 final int[] rowIndices,
                                                 final int[] order,
                                                 final double[] numericValues) {
        n = columnPointers.length - 1;
        if (n <= 0 || columnPointers[0] != 0 || columnPointers[n] != rowIndices.length) {
            throw invalidStructure("Invalid CSC dimensions");
        }
        for (int j = 0; j < n; ++j) {
            if (columnPointers[j] < 0 || columnPointers[j + 1] > rowIndices.length ||
                columnPointers[j] >= columnPointers[j + 1]) {
                throw invalidStructure("Missing diagonal or invalid CSC column pointers");
            }
            int previous = -1;
            for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                final int i = rowIndices[p];
                if (i <= previous || i > j) {
                    throw invalidStructure("CSC upper triangle must have sorted distinct row indices");
                }
                previous = i;
            }
            if (previous != j) {
                throw invalidStructure("CSC structural diagonal is required");
            }
        }

        originalAp = columnPointers;
        originalAi = rowIndices;
        permutation = order == null ? null : order.clone();
        if (permutation == null) {
            ap = columnPointers;
            ai = rowIndices;
            valueMap = null;
        } else {
            if (permutation.length != n) {
                throw invalidStructure("Invalid permutation length");
            }
            final int[] inverse = new int[n];
            Arrays.fill(inverse, -1);
            for (int j = 0; j < n; ++j) {
                final int old = permutation[j];
                if (old < 0 || old >= n || inverse[old] != -1) {
                    throw invalidStructure("Invalid permutation");
                }
                inverse[old] = j;
            }
            // Count then scatter the upper triangle of the symmetrically
            // permuted matrix. Internal row order need not be sorted.
            ap = new int[n + 1];
            for (int j = 0; j < n; ++j) {
                for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                    ++ap[1 + Math.max(inverse[j], inverse[rowIndices[p]])];
                }
            }
            for (int j = 0; j < n; ++j) {
                ap[j + 1] += ap[j];
            }
            final int[] next = ap.clone();
            ai = new int[rowIndices.length];
            valueMap = new int[rowIndices.length];
            for (int j = 0; j < n; ++j) {
                for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                    final int iNew = inverse[rowIndices[p]];
                    final int jNew = inverse[j];
                    final int dest = next[Math.max(iNew, jNew)]++;
                    ai[dest] = Math.min(iNew, jNew);
                    valueMap[p] = dest;
                }
            }
        }

        // Symbolic factorization: find the elimination tree and count the
        // structural nonzeros of each column of L, including potential fill.
        parent = new int[n];
        Arrays.fill(parent, -1);
        final int[] count = new int[n];
        final int[] mark = new int[n];
        Arrays.fill(mark, -1);
        for (int k = 0; k < n; ++k) {
            mark[k] = k;
            for (int p = ap[k]; p < ap[k + 1]; ++p) {
                int i = ai[p];
                while (mark[i] != k) {
                    if (parent[i] == -1) {
                        parent[i] = k;
                    }
                    ++count[i];
                    mark[i] = k;
                    i = parent[i];
                }
            }
        }
        lp = new int[n + 1];
        long total = 0;
        for (int j = 0; j < n; ++j) {
            total += count[j];
            if (total > Integer.MAX_VALUE - 8L) {
                throw invalidStructure("Sparse factor exceeds Java array capacity; use a different ordering");
            }
            lp[j + 1] = (int) total;
        }
        ax = new double[ai.length];
        y = new double[n];
        next = new int[n + 1];

        // Compile all value-independent elimination paths and factor row
        // indices while the symbolic structure is available.
        factorRows = new int[lp[n]];
        rowPatternPointers = new int[n + 1];
        rowPatterns = new int[lp[n]];
        final int[] visited = new int[n];
        final int[] stack = new int[n];
        final int[] path = new int[n];
        Arrays.fill(visited, -1);
        System.arraycopy(lp, 0, next, 0, lp.length);
        for (int k = 0; k < n; ++k) {
            int top = n;
            visited[k] = k;
            for (int p = ap[k]; p < ap[k + 1]; ++p) {
                int i = ai[p];
                int length = 0;
                while (visited[i] != k) {
                    path[length++] = i;
                    visited[i] = k;
                    i = parent[i];
                }
                while (length > 0) {
                    stack[--top] = path[--length];
                }
            }
            final int length = n - top;
            rowPatternPointers[k + 1] = rowPatternPointers[k] + length;
            System.arraycopy(stack, top, rowPatterns, rowPatternPointers[k], length);
            for (int p = rowPatternPointers[k]; p < rowPatternPointers[k + 1]; ++p) {
                factorRows[next[rowPatterns[p]]++] = k;
            }
        }
        initial = numericValues == null ? null : factor(numericValues);
    }

    /**
     * Get the numerical factorization computed at construction.
     * @return initial numerical solver
     */
    public Factorization getSolver() {
        if (initial == null) {
            throw new MathIllegalStateException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                "Numerical factorization has not been requested");
        }
        return initial;
    }

    /**
     * Reuse the symbolic analysis with a new symmetric matrix.
     * @param matrix fully stored symmetric CSC matrix
     * @return independent numerical factorization
     */
    Factorization refactor(final CompressedSparseColumnMatrix matrix) {
        return refactorUpperTriangle(extractUpperTriangle(matrix));
    }

    /**
     * Reuse the symbolic analysis with new values and the same CSC pattern.
     * @param upper upper triangle with exactly the original structural pattern
     * @return independent numerical factorization
     */
    Factorization refactorUpperTriangle(final CompressedSparseColumnMatrix upper) {
        checkSquare(upper);
        if (!Arrays.equals(originalAp, upper.getColumnPointers()) ||
            !Arrays.equals(originalAi, upper.getRowIndices())) {
            throw invalidStructure("The CSC pattern has changed; symbolic reanalysis is required");
        }
        return factor(upper.getValues());
    }

    /** Validate squareness without traversing implicit zeros. */
    private static CompressedSparseColumnMatrix checkSquare(final CompressedSparseColumnMatrix matrix) {
        MathUtils.checkNotNull(matrix);
        if (!matrix.isSquare()) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NON_SQUARE_MATRIX,
                                                   matrix.getRowDimension(), matrix.getColumnDimension());
        }
        return matrix;
    }

    /** Check symmetry and extract the upper triangle in sparse storage. */
    static CompressedSparseColumnMatrix extractUpperTriangle(final CompressedSparseColumnMatrix matrix) {
        final int n = checkSquare(matrix).getRowDimension();
        final int[] mp = matrix.getColumnPointers();
        final int[] mi = matrix.getRowIndices();
        final double[] mx = matrix.getValues();
        final int[] up = new int[n + 1];
        for (int j = 0; j < n; ++j) {
            int count = 0;
            for (int p = mp[j]; p < mp[j + 1]; ++p) {
                final int i = mi[p];
                checkFinite(mx[p]);
                if (mx[p] != matrix.getEntry(j, i)) {
                    throw new MathIllegalArgumentException(LocalizedCoreFormats.NON_SYMMETRIC_MATRIX,
                                                           i, j, 0.0);
                }
                if (i <= j) {
                    ++count;
                }
            }
            up[j + 1] = up[j] + count;
        }
        final int[] ui = new int[up[n]];
        final double[] ux = new double[up[n]];
        for (int j = 0; j < n; ++j) {
            System.arraycopy(mi, mp[j], ui, up[j], up[j + 1] - up[j]);
            System.arraycopy(mx, mp[j], ux, up[j], up[j + 1] - up[j]);
        }
        return new CompressedSparseColumnMatrix(n, n, up, ui, ux);
    }

    /** Create an exception for an invalid structural pattern. */
    private static MathIllegalArgumentException invalidStructure(final String message) {
        return new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE, message);
    }

    /**
     * Get matrix order.
     * @return matrix order
     */
    public int getDimension() {
        return n;
    }

    /**
     * Get number of structural nonzeros below the diagonal of L.
     * @return number of structural nonzeros below the diagonal of L
     */
    public int getStrictLowerNonZeroCount() {
        return lp[n];
    }

    /**
     * Factor values in the analyzed upper-triangular CSC order.
     * The caller must preserve the original pattern; this overload checks only length.
     * Existing solvers retain independent factors.
     * @param values numeric entries in original CSC order
     * @return numerical factorization
     */
    synchronized Factorization factor(final double[] values) {
        MathUtils.checkNotNull(values);
        if (values.length != ai.length) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.DIMENSIONS_MISMATCH,
                                                   values.length, ai.length);
        }
        if (valueMap == null) {
            System.arraycopy(values, 0, ax, 0, values.length);
        } else {
            for (int p = 0; p < values.length; ++p) {
                ax[valueMap[p]] = values[p];
            }
        }
        return factorValues();
    }

    /**
     * Factor a matrix whose stored pattern has been established by the decomposer.
     * @param upper upper triangular CSC matrix
     * @return independent numerical factors
     */
    synchronized Factorization factor(final CompressedSparseColumnMatrix upper) {
        upper.copyValues(ax, valueMap);
        return factorValues();
    }

    /** Update only the numerical factors of the specified solver.
     * @param upper upper triangle with the analyzed pattern
     * @param factors solver from this symbolic analysis
     */
    synchronized void refactorInPlace(final CompressedSparseColumnMatrix upper, final Factorization factors) {
        if (factors.lp != lp) {
            throw invalidStructure("Factors belong to another symbolic analysis");
        }
        upper.copyValues(ax, valueMap);
        factors.positives = -1;
        factors.positives = factorValues(factors.lx, factors.d, factors.dInv);
    }

    /**
     * Compute numerical factors using the symbolic analysis and workspace.
     * @return independent numerical factors
     */
    private Factorization factorValues() {
        final double[] lx = new double[lp[n]];
        final double[] d = new double[n];
        final double[] dInv = new double[n];
        final int positives = factorValues(lx, d, dInv);
        return new Factorization(lp, factorRows, lx, d, dInv, permutation, positives);
    }

    /**
     * Factor the permuted coefficients into the supplied storage.
     * Each column is read only up to its current insertion position.
     * @param lx strictly lower entries of L
     * @param d diagonal entries of D
     * @param dInv reciprocals of the diagonal entries
     * @return number of positive pivots
     */
    private int factorValues(final double[] lx, final double[] d, final double[] dInv) {
        for (final double v : ax) {
            checkFinite(v);
        }
        Arrays.fill(y, 0.0);
        System.arraycopy(lp, 0, next, 0, lp.length);
        int positives = 0;

        // Sparse left-looking LDL with precomputed symbolic paths.
        for (int k = 0; k < n; ++k) {
            for (int p = ap[k]; p < ap[k + 1]; ++p) {
                y[ai[p]] = ax[p];
            }
            double pivot = y[k];
            y[k] = 0.0;
            for (int t = rowPatternPointers[k]; t < rowPatternPointers[k + 1]; ++t) {
                final int i = rowPatterns[t];
                final double yi = y[i];
                y[i] = 0.0;
                for (int p = lp[i]; p < next[i]; ++p) {
                    y[factorRows[p]] -= lx[p] * yi;
                }
                final double lki = yi * dInv[i];
                pivot -= lki * yi;
                lx[next[i]++] = lki;
            }
            checkFinite(pivot);
            if (pivot == 0.0) {
                throw new MathIllegalArgumentException(LocalizedCoreFormats.SINGULAR_MATRIX);
            }
            d[k] = pivot;
            dInv[k] = 1.0 / pivot;
            checkFinite(dInv[k]);
            if (pivot > 0) {
                ++positives;
            }
        }
        return positives;
    }

    /** Reject non-finite arithmetic. */
    private static void checkFinite(final double v) {
        if (!Double.isFinite(v)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NOT_FINITE_NUMBER, v);
        }
    }

    /**
     * Independent numerical factors with sparse triangular solves.
     * Only an explicit call to {@link SparseQuasiDefiniteLDLDecomposer#refactorInPlace}
     * overwrites the factors.
     */
    public static final class Factorization implements DecompositionSolver {
        /** CSC column offsets of the strictly lower factor. */
        private final int[] lp;
        /** CSC row indices of the strictly lower factor. */
        private final int[] li;
        /** Numerical entries of the strictly lower factor. */
        private final double[] lx;
        /** Diagonal entries of D. */
        private final double[] d;
        /** Reciprocals of the diagonal entries of D. */
        private final double[] dInv;
        /** Permutation from factorization order to original order. */
        private final int[] order;
        /** Number of positive pivots, or -1 after a failed numerical update. */
        private int positives;

        private Factorization(final int[] lp, final int[] li, final double[] lx,
                              final double[] d, final double[] dInv,
                              final int[] order, final int positives) {
            this.lp = lp;
            this.li = li;
            this.lx = lx;
            this.d = d;
            this.dInv = dInv;
            this.order = order;
            this.positives = positives;
        }

        /** Prevent access to incomplete numerical factors. */
        private void checkValid() {
            if (!isNonSingular()) {
                throw new MathIllegalStateException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                    "Numerical factorization failed");
            }
        }

        /**
         * Get positive inertia count.
         * @return positive inertia count
         */
        public int getPositivePivotCount() {
            checkValid();
            return positives;
        }

        /**
         * Get negative inertia count.
         * @return negative inertia count
         */
        public int getNegativePivotCount() {
            return d.length - getPositivePivotCount();
        }

        /**
         * Get diagonal of D in factorization order.
         * @return diagonal of D in factorization order
         */
        public RealVector getDiagonal() {
            checkValid();
            return new ArrayRealVector(d, true);
        }

        /**
         * Get the unit lower triangular factor in factorization order.
         * @return independent sparse copy of L
         */
        public CompressedSparseColumnMatrix getL() {
            checkValid();
            final int n = d.length;
            final long size = (long) lp[n] + n;
            if (size > Integer.MAX_VALUE - 8L) {
                throw new MathIllegalArgumentException(LocalizedCoreFormats.NUMBER_TOO_LARGE,
                                                       size, Integer.MAX_VALUE - 8);
            }
            final int[] cp = new int[n + 1];
            final int[] ci = new int[(int) size];
            final double[] cx = new double[(int) size];
            for (int j = 0; j < n; ++j) {
                cp[j] = lp[j] + j;
                ci[cp[j]] = j;
                cx[cp[j]] = 1.0;
                final int count = lp[j + 1] - lp[j];
                System.arraycopy(li, lp[j], ci, cp[j] + 1, count);
                System.arraycopy(lx, lp[j], cx, cp[j] + 1, count);
            }
            cp[n] = (int) size;
            return new CompressedSparseColumnMatrix(n, n, cp, ci, cx);
        }

        /**
         * Get copy of D, using the existing diagonal-matrix class.
         * @return copy of D, using the existing diagonal-matrix class
         */
        public DiagonalMatrix getD() {
            checkValid();
            return new DiagonalMatrix(d);
        }

        /** {@inheritDoc} */
        @Override
        public RealVector solve(final RealVector b) {
            checkValid();
            MathUtils.checkNotNull(b);
            final int n = d.length;
            if (b.getDimension() != n) {
                throw new MathIllegalArgumentException(LocalizedCoreFormats.DIMENSIONS_MISMATCH,
                                                       b.getDimension(), n);
            }
            final double[] x = new double[n];
            for (int i = 0; i < n; ++i) {
                x[i] = b.getEntry(order == null ? i : order[i]);
            }
            // L w = P b. The unit diagonal is implicit.
            for (int j = 0; j < n; ++j) {
                final double xj = x[j];
                for (int p = lp[j]; p < lp[j + 1]; ++p) {
                    x[li[p]] -= lx[p] * xj;
                }
            }
            // D v = w.
            for (int j = 0; j < n; ++j) {
                x[j] *= dInv[j];
            }
            // L^T x = v.
            for (int j = n - 1; j >= 0; --j) {
                double xj = x[j];
                for (int p = lp[j]; p < lp[j + 1]; ++p) {
                    xj -= lx[p] * x[li[p]];
                }
                x[j] = xj;
            }
            if (order == null) {
                return new ArrayRealVector(x, false);
            }
            final double[] result = new double[n];
            for (int j = 0; j < n; ++j) {
                result[order[j]] = x[j];
            }
            return new ArrayRealVector(result, false);
        }

        /** {@inheritDoc} */
        @Override
        public RealMatrix solve(final RealMatrix b) {
            checkValid();
            MathUtils.checkNotNull(b);
            if (b.getRowDimension() != d.length) {
                throw new MathIllegalArgumentException(LocalizedCoreFormats.DIMENSIONS_MISMATCH,
                                                       b.getRowDimension(), d.length);
            }
            final RealMatrix x = MatrixUtils.createRealMatrix(d.length, b.getColumnDimension());
            for (int j = 0; j < b.getColumnDimension(); ++j) {
                x.setColumnVector(j, solve(b.getColumnVector(j)));
            }
            return x;
        }

        /** {@inheritDoc} */
        @Override
        public boolean isNonSingular() {
            return positives >= 0;
        }

        /**
         * Explicit inverse, generally dense. Do not call for large systems.
         * @return inverse matrix
         */
        @Override
        public RealMatrix getInverse() {
            checkValid();
            // The inverse is generally dense. Avoid allocating an additional
            // dense identity; solve one column at a time.
            final RealMatrix result = MatrixUtils.createRealMatrix(d.length, d.length);
            final RealVector unit = new ArrayRealVector(d.length);
            for (int j = 0; j < d.length; ++j) {
                unit.setEntry(j, 1.0);
                result.setColumnVector(j, solve(unit));
                unit.setEntry(j, 0.0);
            }
            return result;
        }

        /** {@inheritDoc} */
        @Override
        public int getRowDimension() {
            return d.length;
        }

        /** {@inheritDoc} */
        @Override
        public int getColumnDimension() {
            return d.length;
        }
    }
}
