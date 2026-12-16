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

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.DecompositionSolver;
import org.hipparchus.linear.DiagonalMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.linear.SparseQuasiDefiniteLDLDecomposer;
import org.hipparchus.linear.SparseQuasiDefiniteLDLDecomposition;
import org.hipparchus.util.FastMath;

/**
 * Sparse KKT solver and unit-relaxation ADMM iteration.
 * <p>Uses AMD-ordered LDL, residual refinement and optional GMRES correction.</p>
 */
final class ADMMQPSparseKKT {
    /** Symmetric Hessian in full CSC storage. */
    private CompressedSparseColumnMatrix H;
    /** Linear objective coefficient. */
    private RealVector q;
    /** Constraint matrix in CSC storage, or null when the QP has no constraints. */
    private CompressedSparseColumnMatrix A;
    /** Number of constraint rows (zero for the unconstrained case). */
    private final int constraintCount;
    /** Maximum number of regularization increases per factorization attempt. */
    private static final int MAX_REGULARIZATION_RETRIES = 10;
    /** Positive regularization of the primal KKT block. */
    private double sigma;
    /** Number of unsuccessful numerical factorizations. */
    private int factorFailures;
    /** Diagonal penalty matrix, absent for an unconstrained QP. */
    private DiagonalMatrix R;
    /** Inverse diagonal penalty matrix, absent for an unconstrained QP. */
    private DiagonalMatrix Rinv;
    /** Lower constraint bounds. */
    private RealVector lb;
    /** Upper constraint bounds. */
    private RealVector ub;
    /** Sparse LDL decomposer for the symmetric KKT system. */
    private final SparseQuasiDefiniteLDLDecomposer decomposer;
    /** Upper triangular CSC representation of the KKT system. */
    private final CompressedSparseColumnMatrix kkt;
    /** Whether the fixed KKT pattern has already been analyzed. */
    private boolean symbolicReady;
    /** Current successful numerical factorization. */
    private DecompositionSolver dsX;
    /** Original Hessian coefficients for refinement and problem compatibility checks. */
    private final CompressedSparseColumnMatrix originalH;
    /** Original constraint coefficients for refinement and problem compatibility checks. */
    private final CompressedSparseColumnMatrix originalA;
    /** Maximum number of correction solves per right-hand side, zero when disabled. */
    private int refineMax;
    /** Optional second-direction correction switch. */
    private boolean gmresEnabled;
    /** Absolute tolerance used by the linear correction criterion. */
    private double epsAbs;
    /** Relative tolerance used by the linear correction criterion. */
    private double epsRel;
    /** Number of extra triangular solves (not ADMM iterations). */
    private int linearCorrections;
    /** Number of accepted correction candidates. */
    private int acceptedLinearCorrections;
    /** Number of attempted second-direction triangular solves. */
    private int secondCorrections;
    /** Number of accepted GMRES candidates. */
    private int acceptedSecondCorrections;
    /** Number of successful numerical factorizations. */
    private int numericFactors;
    /** Infinity norm of the last linear-system residual. */
    private double linearError;
    /** Hessian product at the last accepted linear solution. */
    private RealVector lastHx;
    /** Constraint product at the last accepted linear solution. */
    private RealVector lastAx;

    /** Active box faces detected before rounding the projected coordinate. */
    private final boolean[] activeRows;

    /**
     * Initialize a new KKT solver with a uniform penalty.
     * @param h original symmetric Hessian
     * @param a original constraint matrix, or null for an unconstrained QP
     * @param linear linear objective coefficient
     * @param lower lower constraint bounds
     * @param upper upper constraint bounds
     * @param settings initial penalty, regularization and refinement settings
     * @param failures number of failed factorizations already recorded in this optimization
     */
    ADMMQPSparseKKT(final CompressedSparseColumnMatrix h, final CompressedSparseColumnMatrix a,
                   final RealVector linear, final RealVector lower, final RealVector upper,
                   final SparseADMMQPOption settings, final int failures) {
        constraintCount = a == null ? 0 : a.getRowDimension();
        sigma = settings.getSigma();
        updateProblem(h, a, linear, lower, upper, settings);
        factorFailures = failures;
        originalH = H.copy();
        originalA = A == null ? null : A.copy();
        activeRows = new boolean[constraintCount];
        if (constraintCount > 0) {
            createPenaltyMatrix(settings.getRho());
        }
        decomposer = new SparseQuasiDefiniteLDLDecomposer(true);
        kkt = createKkt();
        factorKkt();
    }

    /**
     * Check new coefficients against the matrices retained for refinement.
     * The caller checks the original row mapping and configured regularization.
     * @param h Hessian of the new problem
     * @param a effective constraint matrix of the new problem
     * @return true if both matrices have identical structure and values
     */
    boolean matches(final CompressedSparseColumnMatrix h, final CompressedSparseColumnMatrix a) {
        return constraintCount == (a == null ? 0 : a.getRowDimension()) &&
               originalH.hasSameStoredEntries(h) &&
               (originalA == null ? a == null : originalA.hasSameStoredEntries(a));
    }

    /**
     * Bind the current problem data and initialize per-call diagnostics.
     * The caller verifies matrix compatibility before reusing existing factors.
     * @param h Hessian
     * @param a effective constraint matrix, or null without constraints
     * @param linear linear objective coefficient
     * @param lower lower bounds
     * @param upper upper bounds
     * @param settings tolerances and refinement settings for this solve
     */
    void updateProblem(final CompressedSparseColumnMatrix h, final CompressedSparseColumnMatrix a,
                       final RealVector linear, final RealVector lower, final RealVector upper,
                       final SparseADMMQPOption settings) {
        H = h;
        A = a;
        q = linear.copy();
        lb = lower;
        ub = upper;
        epsAbs = settings.getEpsAbs();
        epsRel = settings.getEpsRel();
        refineMax = settings.isRefineIteration() ? settings.getRefineMax() : 0;
        gmresEnabled = settings.isGmresEnabled() && refineMax >= 2;
        numericFactors = 0;
        factorFailures = 0;
        linearCorrections = 0;
        acceptedLinearCorrections = 0;
        secondCorrections = 0;
        acceptedSecondCorrections = 0;
    }

    /**
     * Project the previous primal-dual point onto the current constraint box.
     * @param x previous primal point
     * @param y previous signed multipliers
     * @return projection of {@code A x + R^(-1) y}
     */
    RealVector projectStart(final RealVector x, final RealVector y) {
        final RealVector z = A.operate(x);
        for (int i = 0; i < constraintCount; ++i) {
            final double v = Math.fma(Rinv.getEntry(i, i), y.getEntry(i), z.getEntry(i));
            z.setEntry(i, FastMath.min(FastMath.max(v, lb.getEntry(i)), ub.getEntry(i)));
        }
        return z;
    }

    /**
     * Get number of auxiliary linear solves.
     * @return number of auxiliary linear solves
     */
    int getLinearCorrections() {
        return linearCorrections;
    }

    /**
     * Get number of accepted correction candidates.
     * @return number of accepted correction candidates
     */
    int getAcceptedLinearCorrections() {
        return acceptedLinearCorrections;
    }

    /**
     * Get number of second-direction triangular solves.
     * @return number of second-direction triangular solves
     */
    int getSecondCorrections() {
        return secondCorrections;
    }

    /**
     * Get number of accepted GMRES candidates.
     * @return number of accepted GMRES candidates
     */
    int getAcceptedSecondCorrections() {
        return acceptedSecondCorrections;
    }

    /**
     * Get number of successful numeric factorizations.
     * @return number of successful numeric factorizations
     */
    int getNumericFactors() {
        return numericFactors;
    }

    /**
     * Get last compensated linear-system residual norm.
     * @return last compensated linear-system residual norm
     */
    double getLinearError() {
        return linearError;
    }

    /**
     * Get cached Hessian product.
     * @return cached Hessian product
     */
    RealVector getLastHx() {
        return lastHx;
    }

    /**
     * Get cached constraint product.
     * @return cached constraint product
     */
    RealVector getLastAx() {
        return lastAx;
    }

    /**
     * Update the penalties according to the active-box rule of SuperADMM.
     * The symbolic factorization and permutation remain unchanged.
     * @param bound current symmetric penalty bound
     * @param factor multiplier for active constraints and divisor for inactive constraints
     * @return whether the penalties changed
     * @throws MathIllegalArgumentException if the numerical factorization fails
     */
    boolean updateIndividualPenalties(final double bound, final double factor) {
        final int m = constraintCount;
        final double[] weights = R.getDataRef();
        final double[] inverse = Rinv.getDataRef();
        final double lower = 1.0 / bound;
        boolean changed = false;
        for (int i = 0; i < m; ++i) {
            final double old = weights[i];
            final boolean active = activeRows[i];
            final double weight = Math.max(lower, Math.min(bound, active ? factor * old : old / factor));
            changed |= weight != old;
            weights[i] = weight;
            inverse[i] = 1.0 / weight;
        }
        if (changed) {
            factorKkt();
        }
        return changed;
    }

    /** Initialize the uniform positive penalty.
     * @param rho initial penalty
     */
    private void createPenaltyMatrix(final double rho) {
        final double[] weights = new double[constraintCount];
        final double[] inverse = new double[constraintCount];
        Arrays.fill(weights, rho);
        Arrays.fill(inverse, 1.0 / rho);
        R = new DiagonalMatrix(weights, false);
        Rinv = new DiagonalMatrix(inverse, false);
    }

    /**
     * Assemble the symmetric KKT system in upper-triangular CSC storage.
     * @return KKT matrix
     */
    private CompressedSparseColumnMatrix createKkt() {
        final int m = constraintCount;
        final RealVector negative = new ArrayRealVector(m);
        for (int i = 0; i < m; ++i) {
            negative.setEntry(i, -Rinv.getEntry(i, i));
        }
        return ADMMQPMatrices.kkt(H, A == null ? null : A.transpose(), sigma, negative);
    }

    /**
     * Factor the current KKT matrix. If numerical factorization fails, increase
     * the primal and dual regularization together, preserving the sparsity pattern.
     * @throws MathIllegalArgumentException if the retry budget is exhausted
     */
    private void factorKkt() {
        int retries = 0;
        final int n = H.getRowDimension();
        for (int j = 0; j < constraintCount; ++j) {
            kkt.setEntry(n + j, n + j, -Rinv.getEntry(j, j));
        }
        while (true) {
            try {
                final SparseQuasiDefiniteLDLDecomposition.Factorization f = symbolicReady ?
                        decomposer.refactorUnchangedStructure(kkt) : decomposer.decompose(kkt);
                if (f.getPositivePivotCount() != n) {
                    throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                           "Unexpected KKT inertia");
                }
                dsX = f;
                symbolicReady = true;
                ++numericFactors;
                return;
            } catch (MathIllegalArgumentException ex) {
                ++factorFailures;
                if (++retries > MAX_REGULARIZATION_RETRIES) {
                    throw ex;
                }
                sigma *= 100.0;
                for (int j = 0; j < n; ++j) {
                    kkt.setEntry(j, j, H.getEntry(j, j) + sigma);
                }
                for (int j = 0; j < constraintCount; ++j) {
                    final double rho = R.getEntry(j, j) / 100.0;
                    R.setEntry(j, j, rho);
                    Rinv.setEntry(j, j, 1.0 / rho);
                    kkt.setEntry(n + j, n + j, -Rinv.getEntry(j, j));
                }
            }
        }
    }

    /**
     * Get the number of unsuccessful numerical factorizations.
     * @return number of unsuccessful factorizations
     */
    int getFactorFailures() {
        return factorFailures;
    }

    /**
     * Accumulate a product using TwoSum and the FMA product error.
     * @param high leading sums
     * @param low accumulated roundoff terms
     * @param i component to update
     * @param a first factor
     * @param b second factor
     */
    private static void accumulateProduct(final double[] high, final double[] low,
                                          final int i, final double a, final double b) {
        final double product = a * b;
        final double old = high[i];
        final double sum = old + product;
        final double z = sum - old;
        low[i] += (old - (sum - z)) + (product - z) + Math.fma(a, b, -product);
        high[i] = sum;
    }

    /**
     * Evaluate the residual K s - f using compensated sparse products.
     * Original Hessian and constraint matrices are retained for refinement.
     * @param solution primal and auxiliary blocks of s
     * @param rhs right-hand side f
     * @return compensated residual in original coordinates
     */
    private RealVector accurateKktResidual(final RealVector solution, final RealVector rhs) {
        final int n = H.getRowDimension();
        final int m = constraintCount;
        final double[] high = new double[n + m];
        final double[] low = new double[n + m];
        final double[] values = solution.toArray();
        for (int i = 0; i < high.length; ++i) {
            high[i] = -rhs.getEntry(i);
        }
        for (int j = 0; j < n; ++j) {
            final int column = j;
            final double xj = values[j];
            originalH.forEachStoredEntry(column, (row, value) ->
                    accumulateProduct(high, low, row, value, xj));
            accumulateProduct(high, low, column, sigma, xj);
            if (originalA != null) {
                originalA.forEachStoredEntry(column, (row, value) -> {
                    accumulateProduct(high, low, column, value, values[n + row]);
                    accumulateProduct(high, low, n + row, value, xj);
                });
            }
        }
        for (int i = 0; i < m; ++i) {
            accumulateProduct(high, low, n + i, -Rinv.getEntry(i, i), values[n + i]);
        }
        for (int i = 0; i < high.length; ++i) {
            high[i] += low[i];
        }
        return new ArrayRealVector(high, false);
    }

    /**
     * Compute the optional right-preconditioned, two-direction GMRES correction.
     * The first LDL correction is reused. Two modified Gram-Schmidt passes and
     * a two-column QR solve avoid forming normal equations.
     * @param base original linear solution
     * @param residual original linear residual
     * @param first first LDL correction
     * @return candidate solution or null if a valid candidate cannot be formed
     */
    private RealVector gmresSecond(final RealVector base, final RealVector residual,
                                   final RealVector first) {
        final RealVector r = residual.mapMultiply(-1);
        final double nr = r.getNorm();
        if (!(nr > 0) || !Double.isFinite(nr)) {
            return null;
        }
        final RealVector zero = new ArrayRealVector(base.getDimension());
        final RealVector w1 = accurateKktResidual(first, zero);
        final double nw1 = w1.getNorm();
        if (!(nw1 > 0) || !Double.isFinite(nw1)) {
            return null;
        }
        final RealVector vr = r.mapDivide(nr);
        RealVector v2 = w1.subtract(r);
        v2 = v2.combine(1.0, -vr.dotProduct(v2), vr);
        v2 = v2.combine(1.0, -vr.dotProduct(v2), vr);
        final double nv2 = v2.getNorm();
        final RealVector q1 = w1.mapDivide(nw1);
        final double g1 = q1.dotProduct(r);
        if (!Double.isFinite(nv2)) {
            return null;
        }
        if (nv2 <= 8 * Math.ulp(1.0) * nw1) {
            return base.add(first.mapMultiply(g1 / nw1));
        }
        v2.mapDivideToSelf(nv2);
        ++linearCorrections;
        ++secondCorrections;
        final RealVector second = dsX.solve(v2);
        final RealVector w2 = accurateKktResidual(second, zero);
        double h12 = q1.dotProduct(w2);
        RealVector orth = w2.combine(1.0, -h12, q1);
        final double h12extra = q1.dotProduct(orth);
        orth = orth.combine(1.0, -h12extra, q1);
        h12 += h12extra;
        final double h22 = orth.getNorm();
        final double nw2 = w2.getNorm();
        if (!Double.isFinite(h22) || !Double.isFinite(nw2)) {
            return null;
        }
        double beta = 0;
        if (h22 > 8 * Math.ulp(1.0) * nw2) {
            beta = orth.mapDivide(h22).dotProduct(r) / h22;
        }
        final double coeff = (g1 - h12 * beta) / nw1;
        if (!Double.isFinite(coeff)) {
            return null;
        }
        return base.add(first.combine(coeff, beta, second));
    }

    /**
     * Perform one unit-relaxation ADMM iteration. The projection is evaluated
     * using the cancellation-resistant identity z + R^-1 v. Each signed
     * multiplier is updated from the KKT multiplier and the projected iterate.
     * @param xold previous primal iterate
     * @param yold previous signed multiplier
     * @param zold previous projected iterate
     * @return new ADMM iterate
     */
    ADMMQPSolution iterate(final RealVector xold, final RealVector yold, final RealVector zold) {
        // Form the right-hand side of the current regularized KKT system.
        final RealVector rhs = xold.mapMultiply(sigma).subtract(q)
                                  .append(zold.subtract(Rinv.operate(yold)));
        final RealVector solution = solveCorrected(rhs);
        final RealVector xtilde = solution.getSubVector(0, H.getRowDimension());
        final RealVector vtilde = solution.getSubVector(H.getRowDimension(), constraintCount);
        lastHx = H.operate(xtilde);
        lastAx = A.operate(xtilde);
        // For unit relaxation, ztilde + R^-1 yold = zold + R^-1 vtilde.
        // This identity avoids subtracting and adding the old dual multiplier.
        final RealVector z = new ArrayRealVector(constraintCount);
        final RealVector y = new ArrayRealVector(constraintCount);
        for (int i = 0; i < constraintCount; ++i) {
            final double v = vtilde.getEntry(i);
            final double p = Math.fma(Rinv.getEntry(i, i), v, zold.getEntry(i));
            final double lower = lb.getEntry(i);
            final double upper = ub.getEntry(i);
            final double zi = FastMath.min(FastMath.max(p, lower), upper);
            // Evaluate the distances before adding a small increment to zold.
            // A rounded projection can coincide with a bound even when the
            // unrounded argument lies strictly inside the interval.
            activeRows[i] = lower == upper ||
                (Double.isFinite(lower) &&
                 Math.fma(Rinv.getEntry(i, i), v, zold.getEntry(i) - lower) <= 0.0) ||
                (Double.isFinite(upper) &&
                 Math.fma(Rinv.getEntry(i, i), v, zold.getEntry(i) - upper) >= 0.0);
            z.setEntry(i, zi);
            y.setEntry(i, Math.fma(R.getEntry(i, i), zold.getEntry(i) - zi, v));
        }
        return new ADMMQPSolution(xtilde, vtilde, y, z);
    }

    /**
     * Compute one proximal iteration without constraint projection.
     * @param x previous primal iterate
     * @return next primal iterate
     */
    RealVector iterateUnconstrained(final RealVector x) {
        final RealVector solution = solveCorrected(x.mapMultiply(sigma).subtract(q));
        lastHx = H.operate(solution);
        lastAx = new ArrayRealVector(0);
        return solution;
    }

    /**
     * Solve the KKT system and refine its numerical residual.
     * The correction threshold is 0.1 times the maximum of the absolute
     * tolerance and the relative tolerance times the infinity norm of the
     * right-hand side. Iterative refinement reuses the current LDL factors
     * and retains only strict decreases of the compensated residual norm.
     * With GMRES enabled, a single LDL correction supplies the first
     * direction and a second direction is considered if needed.
     * @param rhs KKT right-hand side
     * @return corrected solution
     */
    private RealVector solveCorrected(final RealVector rhs) {
        final double correctionThreshold =
            0.1 * FastMath.max(epsAbs, epsRel * rhs.getLInfNorm());
        // Solve with the current LDL factors.
        RealVector solution = dsX.solve(rhs);

        // Measure the actual linear equation error, not the ADMM residual.
        RealVector residual = accurateKktResidual(solution, rhs);
        linearError = residual.getLInfNorm();
        for (int i = 0; i < refineMax && linearError > correctionThreshold &&
                        Double.isFinite(linearError); ++i) {
            final RealVector base = solution;
            ++linearCorrections;
            final RealVector correction = dsX.solve(residual.mapMultiply(-1.0));
            final RealVector trial = solution.add(correction);
            final RealVector trialResidual = accurateKktResidual(trial, rhs);
            final double trialError = trialResidual.getLInfNorm();
            if (trialError < linearError) {
                solution = trial;
                linearError = trialError;
                ++acceptedLinearCorrections;
            } else if (!gmresEnabled) {
                break;
            }
            if (gmresEnabled && linearError > correctionThreshold) {
                final RealVector gmres = gmresSecond(base, residual, correction);
                if (gmres != null) {
                    final double error = accurateKktResidual(gmres, rhs).getLInfNorm();
                    if (error < linearError) {
                        solution = gmres;
                        linearError = error;
                        ++acceptedLinearCorrections;
                        ++acceptedSecondCorrections;
                    }
                }
                break;
            }
            residual = trialResidual;
        }
        return solution;
    }
}
