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

package org.hipparchus.optim.nonlinear.vector.constrained;

import java.util.Arrays;

import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.linear.SparseQuasiDefiniteLDLDecomposer;
import org.hipparchus.linear.SparseQuasiDefiniteLDLDecomposition;
import org.hipparchus.util.FastMath;

/**
 * Active-set polishing of a converged sparse ADMM solution.
 * <p>Uses an approach based on
 * <a href="https://github.com/osqp/osqp/blob/v1.0.0/src/polish.c">OSQP</a>.
 * A candidate is retained only if it preserves convergence and reduces the
 * normalized original-problem KKT error.</p>
 */
final class SparseADMMFinalPolish {

    /** Positive regularization of both KKT diagonal blocks. */
    private static final double DELTA = 1.0e-6;

    /** Threshold used to identify a negligible residual. */
    private static final double NEGLIGIBLE_RESIDUAL = 1.0e-10;

    /** Utility class. */
    private SparseADMMFinalPolish() { }

    /**
     * Retained state and work performed by a polishing attempt.
     * @param state accepted candidate or the unchanged input state
     * @param primalResidual primal residual of the retained state, if evaluated
     * @param dualResidual stationarity residual of the retained state, if evaluated
     * @param numericFactors successful numerical factorizations
     * @param linearSolves solves with the polishing factors
     * @param factorFailures unsuccessful numerical factorizations
     * @param accepted whether the candidate replaced the input state
     */
    record Result(ADMMQPSolution state, double primalResidual, double dualResidual,
                  int numericFactors, int linearSolves, int factorFailures, boolean accepted) { }

    /**
     * Original-problem residuals and magnitudes used by the stopping criteria.
     * @param primal splitting residual norm
     * @param dual stationarity residual norm
     * @param constraint maximum original feasibility and normal-cone residual
     * @param primalScale magnitude of the primal constraint products
     * @param dualScale magnitude of the stationarity terms
     */
    private record Residuals(double primal, double dual, double constraint,
                             double primalScale, double dualScale) {

        /**
         * Normalize all residuals using fixed primal and dual tolerances.
         * @param primalTolerance fixed primal tolerance
         * @param dualTolerance fixed dual tolerance
         * @return maximum normalized residual
         */
        double error(final double primalTolerance, final double dualTolerance) {
            return FastMath.max(FastMath.max(primal, constraint) / primalTolerance,
                                dual / dualTolerance);
        }

        /**
         * Check the original QP stopping criteria at this point.
         * @param epsAbs absolute convergence tolerance
         * @param epsRel relative convergence tolerance
         * @return true if all residuals satisfy their mixed tolerances
         */
        boolean converged(final double epsAbs, final double epsRel) {
            final double primalTolerance = epsAbs + epsRel * primalScale;
            final double dualTolerance = epsAbs + epsRel * dualScale;
            return Double.isFinite(primalTolerance) && Double.isFinite(dualTolerance) &&
                   FastMath.max(primal, constraint) < primalTolerance && dual < dualTolerance;
        }
    }

    /**
     * Polish a converged point without modifying its state or the ADMM factors.
     * @param h symmetric Hessian stored with both triangles
     * @param a effective constraint matrix
     * @param q linear objective coefficient
     * @param lower lower constraint bounds
     * @param upper upper constraint bounds
     * @param state converged state with signed ADMM multipliers
     * @param epsAbs positive absolute convergence tolerance
     * @param epsRel nonnegative relative convergence tolerance
     * @param refinementIterations nonnegative number of correction solves
     * @return retained state and polishing diagnostics
     */
    static Result polish(final RealMatrix h,
                         final ADMMQPMatrices.Constraints a,
                         final RealVector q, final RealVector lower, final RealVector upper,
                         final ADMMQPSolution state, final double epsAbs, final double epsRel,
                         final int refinementIterations) {
        final int n = h.getRowDimension();
        final int m = lower.getDimension();
        final int[] rowMap = new int[m];
        final double[] activeBounds = new double[m];
        Arrays.fill(rowMap, -1);
        int activeCount = 0;
        for (int i = 0; i < m; ++i) {
            final double li = lower.getEntry(i);
            final double ui = upper.getEntry(i);
            final double yi = state.getLambda().getEntry(i);
            final double zi = state.getZ().getEntry(i);
            if (zi - li < -yi || li == ui) {
                rowMap[i] = activeCount;
                activeBounds[activeCount++] = li;
            } else if (ui - zi < yi) {
                rowMap[i] = activeCount;
                activeBounds[activeCount++] = ui;
            }
        }
        if (activeCount == 0) {
            return new Result(state, Double.NaN, Double.NaN, 0, 0, 0, false);
        }

        final Residuals before = residuals(h, a, q, lower, upper, state);
        if (before == null) {
            return new Result(state, Double.NaN, Double.NaN, 0, 0, 0, false);
        }
        final double primalTolerance = epsAbs + epsRel * before.primalScale();
        final double dualTolerance = epsAbs + epsRel * before.dualScale();
        if (!Double.isFinite(primalTolerance) || !Double.isFinite(dualTolerance)) {
            return new Result(state, before.primal(), before.dual(), 0, 0, 0, false);
        }

        final RealVector rhs = new ArrayRealVector(n + activeCount);
        for (int i = 0; i < n; ++i) {
            rhs.setEntry(i, -q.getEntry(i));
        }
        for (int i = 0; i < activeCount; ++i) {
            rhs.setEntry(n + i, activeBounds[i]);
        }
        final CompressedSparseColumnMatrix kkt = ADMMQPMatrices.kkt(h, a, rowMap, DELTA,
                new ArrayRealVector(activeCount, -DELTA));
        final SparseQuasiDefiniteLDLDecomposition.Factorization factors;
        try {
            factors = new SparseQuasiDefiniteLDLDecomposer(true).decompose(kkt);
        } catch (MathIllegalArgumentException ex) {
            return new Result(state, before.primal(), before.dual(), 0, 0, 1, false);
        }
        if (factors.getPositivePivotCount() != n) {
            return new Result(state, before.primal(), before.dual(), 0, 0, 1, false);
        }

        RealVector solution = factors.solve(rhs);
        for (int iteration = 0; iteration < refinementIterations; ++iteration) {
            // Apply the original active-set equations without materializing a submatrix.
            final RealVector product = activeProduct(h, a, rowMap, solution);
            solution = solution.add(factors.solve(rhs.subtract(product)));
        }

        final RealVector polishedX = solution.getSubVector(0, n);
        final RealVector polishedY = new ArrayRealVector(m);
        for (int i = 0; i < m; ++i) {
            if (rowMap[i] >= 0) {
                polishedY.setEntry(i, solution.getEntry(n + rowMap[i]));
            }
        }
        final RealVector polishedZ = a.operate(polishedX);
        for (int i = 0; i < m; ++i) {
            // Project (z, y) onto the normal cone of the original constraint box.
            final double w = polishedY.getEntry(i) + polishedZ.getEntry(i);
            final double zi = project(w, lower.getEntry(i), upper.getEntry(i));
            polishedZ.setEntry(i, zi);
            polishedY.setEntry(i, w - zi);
        }
        final ADMMQPSolution candidate = new ADMMQPSolution(polishedX, null, polishedY, polishedZ);
        final Residuals after = residuals(h, a, q, lower, upper, candidate);
        final boolean osqpAccept = after != null &&
            ((after.primal() < before.primal() && after.dual() < before.dual()) ||
             (after.primal() < before.primal() && before.dual() < NEGLIGIBLE_RESIDUAL) ||
             (after.dual() < before.dual() && before.primal() < NEGLIGIBLE_RESIDUAL));
        if (osqpAccept && after.converged(epsAbs, epsRel) &&
            after.error(primalTolerance, dualTolerance) < before.error(primalTolerance, dualTolerance)) {
            return new Result(candidate, after.primal(), after.dual(),
                              1, refinementIterations + 1, 0, true);
        }
        return new Result(state, before.primal(), before.dual(),
                          1, refinementIterations + 1, 0, false);
    }

    /**
     * Multiply by the unregularized KKT matrix on the active rows.
     * Accumulate the two constraint products in one pass over the constraint coefficients.
     * @param h Hessian
     * @param a constraint matrix
     * @param rowMap active row indices, or -1 for inactive rows
     * @param solution concatenated primal variables and active multipliers
     * @return concatenated stationarity and active constraint products
     */
    private static RealVector activeProduct(final RealMatrix h,
                                            final ADMMQPMatrices.Constraints a,
                                            final int[] rowMap, final RealVector solution) {
        final int n = h.getRowDimension();
        final RealVector hx = h.operate(solution.getSubVector(0, n));
        final double[] product = new double[solution.getDimension()];
        a.forEachStoredEntry((row, column, value) -> {
            final int active = rowMap[row];
            if (active >= 0) {
                product[column] += value * solution.getEntry(n + active);
                product[n + active] += value * solution.getEntry(column);
            }
        });
        for (int i = 0; i < n; ++i) {
            product[i] = hx.getEntry(i) + product[i];
        }
        return new ArrayRealVector(product, false);
    }

    /**
     * Evaluate the original QP residuals without modifying the supplied vectors.
     * @param h symmetric Hessian
     * @param a constraint matrix
     * @param q linear objective coefficient
     * @param lower lower constraint bounds
     * @param upper upper constraint bounds
     * @param state primal, dual and projected variables
     * @return finite residuals, or null if a value is non-finite
     */
    private static Residuals residuals(final RealMatrix h,
                                      final ADMMQPMatrices.Constraints a, final RealVector q,
                                      final RealVector lower, final RealVector upper,
                                      final ADMMQPSolution state) {
        if (!isFinite(state.getX()) || !isFinite(state.getLambda()) || !isFinite(state.getZ())) {
            return null;
        }
        final RealVector ax = a.operate(state.getX());
        final RealVector hx = h.operate(state.getX());
        final RealVector aty = a.preMultiply(state.getLambda());
        if (!isFinite(ax) || !isFinite(hx) || !isFinite(aty)) {
            return null;
        }
        double primal = 0.0;
        double dual = 0.0;
        double constraint = 0.0;
        for (int i = 0; i < ax.getDimension(); ++i) {
            final double value = ax.getEntry(i);
            final double lo = lower.getEntry(i);
            final double hi = upper.getEntry(i);
            primal = FastMath.max(primal, FastMath.abs(value - state.getZ().getEntry(i)));
            constraint = FastMath.max(constraint, FastMath.max(lo - value, value - hi));
            final double projected = project(value + state.getLambda().getEntry(i), lo, hi);
            constraint = FastMath.max(constraint, FastMath.abs(value - projected));
        }
        for (int j = 0; j < hx.getDimension(); ++j) {
            dual = FastMath.max(dual, FastMath.abs(hx.getEntry(j) + q.getEntry(j) + aty.getEntry(j)));
        }
        if (!Double.isFinite(primal) || !Double.isFinite(dual) || !Double.isFinite(constraint)) {
            return null;
        }
        return new Residuals(primal, dual, constraint,
                             FastMath.max(ax.getLInfNorm(), state.getZ().getLInfNorm()),
                             FastMath.max(hx.getLInfNorm(), FastMath.max(q.getLInfNorm(), aty.getLInfNorm())));
    }

    /**
     * Project a value onto a closed interval with possibly infinite endpoints.
     * @param value value to project
     * @param lower lower endpoint
     * @param upper upper endpoint
     * @return projected value
     */
    private static double project(final double value, final double lower, final double upper) {
        return FastMath.min(FastMath.max(value, lower), upper);
    }

    /**
     * Check that every vector entry is finite.
     * @param vector vector to check
     * @return true if no entry is NaN or infinite
     */
    private static boolean isFinite(final RealVector vector) {
        for (int i = 0; i < vector.getDimension(); ++i) {
            if (!Double.isFinite(vector.getEntry(i))) {
                return false;
            }
        }
        return true;
    }
}
