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

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.optim.OptimizationData;

/**
 * Settings for {@link SparseADMMQPSolver}.
 * <p>For a quadratic objective with Hessian {@code H} and linear term {@code q},
 * the solver uses {@code z} for the projection onto the constraint bounds and
 * {@code y} for the signed multipliers. With infinity norms, convergence requires
 * both of the following inequalities.</p>
 * <ul>
 *   <li>{@code ||Ax - z|| < epsAbs + epsRel * max(||Ax||, ||z||)}</li>
 *   <li>{@code ||Hx + q + A^T y|| < epsAbs + epsRel * max(||Hx||, ||q||, ||A^T y||)}</li>
 * </ul>
 * <p>Each iteration solves a regularized KKT system, optionally refines that
 * solution, projects the constraints and tests convergence. Penalty updates
 * apply to the next iteration. Final polishing is independent of refinement.
 * Use {@link org.hipparchus.optim.MaxIter} to limit the number of ADMM iterations.</p>
 * <p>The solver uses unit relaxation and unscaled problem data.</p>
 * @since 5.1
 */
public class SparseADMMQPOption implements OptimizationData {

    /** Default absolute tolerance for both QP residuals. */
    public static final double DEFAULT_EPS_ABS = 1.0e-9;

    /** Default relative tolerance for both QP residuals. */
    public static final double DEFAULT_EPS_REL = 1.0e-12;

    /** Default initial proximal regularization. */
    public static final double DEFAULT_SIGMA = 1.0e-6;

    /** Default common initial constraint penalty. */
    public static final double DEFAULT_RHO = 0.1;

    /** Default adaptation of individual constraint penalties. */
    public static final boolean DEFAULT_RHO_UPDATE = true;

    /** Default multiplicative penalty update factor. */
    public static final double DEFAULT_RHO_UPDATE_FACTOR = 500.0;

    /** Default iterative refinement of each ADMM linear solve. */
    public static final boolean DEFAULT_REFINE_ITERATION = true;

    /** Default maximum number of corrections per ADMM linear solve. */
    public static final int DEFAULT_REFINE_MAX = 10;

    /** Default final active-set polishing. */
    public static final boolean DEFAULT_POLISH = true;

    /** Default number of corrections after the initial polishing solve. */
    public static final int DEFAULT_POLISH_MAX = 3;

    /** Default reuse of the previous primal point and multipliers. */
    public static final boolean DEFAULT_HOT_START = false;

    /** Absolute tolerance for both QP residuals. */
    private double epsAbs = DEFAULT_EPS_ABS;

    /** Relative tolerance for both QP residuals. */
    private double epsRel = DEFAULT_EPS_REL;

    /** Initial proximal regularization. */
    private double sigma = DEFAULT_SIGMA;

    /** Common initial constraint penalty. */
    private double rho = DEFAULT_RHO;

    /** Adaptation of individual constraint penalties. */
    private boolean updateRho = DEFAULT_RHO_UPDATE;

    /** Multiplicative penalty update factor. */
    private double rhoUpdateFactor = DEFAULT_RHO_UPDATE_FACTOR;

    /** Iterative refinement of each ADMM linear solve. */
    private boolean refineIteration = DEFAULT_REFINE_ITERATION;

    /** Maximum number of corrections per ADMM linear solve. */
    private int refineMax = DEFAULT_REFINE_MAX;

    /** Final active-set polishing. */
    private boolean polish = DEFAULT_POLISH;

    /** Number of corrections after the initial polishing solve. */
    private int polishMax = DEFAULT_POLISH_MAX;

    /** Reuse of the previous primal point and multipliers. */
    private boolean hotStart = DEFAULT_HOT_START;

    /** Construct options with the default values. */
    public SparseADMMQPOption() {
    }

    /** Set the absolute tolerance.
     * This is the accuracy floor for small QP residuals and also enters the
     * linear refinement threshold. The default is {@value #DEFAULT_EPS_ABS}.
     * @param eps positive finite tolerance
     * @throws MathIllegalArgumentException if the tolerance is invalid
     * @see #setRefineIteration(boolean)
     */
    public void setEpsAbs(final double eps) {
        if (!(eps > 0.0) || !Double.isFinite(eps)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid absolute tolerance");
        }
        epsAbs = eps;
    }

    /** Get the absolute tolerance.
     * @return absolute tolerance
     */
    public double getEpsAbs() {
        return epsAbs;
    }

    /** Set the relative tolerance.
     * Zero selects absolute tolerances only, including for linear refinement.
     * The default is {@value #DEFAULT_EPS_REL}.
     * @param eps nonnegative finite tolerance
     * @throws MathIllegalArgumentException if the tolerance is invalid
     */
    public void setEpsRel(final double eps) {
        if (!(eps >= 0.0) || !Double.isFinite(eps)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid relative tolerance");
        }
        epsRel = eps;
    }

    /** Get the relative tolerance.
     * @return relative tolerance
     */
    public double getEpsRel() {
        return epsRel;
    }

    /** Set the initial proximal regularization.
     * The primal KKT block is {@code H + sigma I}. The corresponding right-hand
     * side includes {@code sigma} times the previous primal iterate.
     * A failed factorization can trigger a retry with a larger regularization
     * and smaller penalties. The default is {@value #DEFAULT_SIGMA}.
     * @param sigma positive finite regularization
     * @throws MathIllegalArgumentException if the regularization is invalid
     */
    public void setSigma(final double sigma) {
        if (!(sigma > 0.0) || !Double.isFinite(sigma)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid proximal regularization");
        }
        this.sigma = sigma;
    }

    /** Get the initial proximal regularization.
     * @return initial regularization
     */
    public double getSigma() {
        return sigma;
    }

    /** Set the common initial penalty for all constraints.
     * Each solve starts with {@code R = rho I} and dual KKT block {@code -R^(-1)}.
     * The default is {@value #DEFAULT_RHO}.
     * @param rho positive finite penalty with a finite reciprocal
     * @throws MathIllegalArgumentException if the penalty is invalid
     * @see #setUpdateRho(boolean)
     */
    public void setRho(final double rho) {
        if (!(rho > 0.0) || !Double.isFinite(rho) || !Double.isFinite(1.0 / rho)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid initial penalty");
        }
        this.rho = rho;
    }

    /** Get the initial penalty shared by all constraints.
     * @return initial penalty
     */
    public double getRho() {
        return rho;
    }

    /** Enable or disable adaptive constraint penalties.
     * When enabled (the default), the solver uses the projection of the refined
     * KKT solution to identify active bounds. If another iteration is needed,
     * it adjusts the penalties and refactors only when a penalty changes.
     * Disabling adaptation still permits recovery from a failed factorization.
     * @param enabled whether to update the penalties between iterations
     * @see #setRhoUpdateFactor(double)
     */
    public void setUpdateRho(final boolean enabled) {
        updateRho = enabled;
    }

    /** Check whether adaptive constraint penalties are enabled.
     * @return true if penalties may be updated between iterations
     */
    public boolean updateRho() {
        return updateRho;
    }

    /** Set the penalty update factor.
     * Active constraints (including equalities) have their penalty multiplied by
     * the factor. Inactive constraints have it divided by the factor. The result
     * is clipped to {@code [1/B, B]}, where {@code B} starts at 1e8 and is halved
     * when the linear residual reaches or exceeds the larger QP residual.
     * The default factor is {@value #DEFAULT_RHO_UPDATE_FACTOR}.
     * @param factor finite factor strictly greater than one
     * @throws MathIllegalArgumentException if the factor is invalid
     * @see #setUpdateRho(boolean)
     */
    public void setRhoUpdateFactor(final double factor) {
        if (!Double.isFinite(factor) || factor <= 1.0) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Penalty update factor must be finite and greater than one");
        }
        rhoUpdateFactor = factor;
    }

    /** Get the penalty update factor.
     * @return penalty update factor
     */
    public double getRhoUpdateFactor() {
        return rhoUpdateFactor;
    }

    /** Enable or disable iterative refinement of the ADMM linear systems.
     * When enabled (the default), corrections reuse the current LDL factors
     * while the compensated residual norm exceeds
     * {@code 0.1 * max(epsAbs, epsRel * ||rhs||)} in the infinity norm.
     * A trial that fails to reduce the norm strictly is discarded and ends
     * refinement. The solver measures the residual even if refinement is disabled.
     * @param enabled whether to refine each ADMM linear solve
     * @see #setRefineMax(int)
     */
    public void setRefineIteration(final boolean enabled) {
        refineIteration = enabled;
    }

    /** Check whether ADMM linear solves may be refined.
     * @return true if iterative refinement is enabled
     */
    public boolean isRefineIteration() {
        return refineIteration;
    }

    /** Set the correction limit per ADMM right-hand side.
     * The initial direct solve is excluded. The default is {@value #DEFAULT_REFINE_MAX}.
     * @param maximum positive correction limit
     * @throws MathIllegalArgumentException if the limit is less than one
     * @see #setRefineIteration(boolean)
     */
    public void setRefineMax(final int maximum) {
        if (maximum < 1) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NUMBER_TOO_SMALL, maximum, 1);
        }
        refineMax = maximum;
    }

    /** Get the correction limit, even when refinement is disabled.
     * @return maximum number of corrections per ADMM linear solve
     */
    public int getRefineMax() {
        return refineMax;
    }

    /** Enable or disable final active-set polishing.
     * When enabled (the default), a converged constrained solution can be
     * polished once using the estimated active set. The solver retains the
     * candidate only if it meets the QP tolerances and improves accuracy.
     * @param enabled whether to attempt final polishing
     * @see #setPolishMax(int)
     */
    public void setPolish(final boolean enabled) {
        polish = enabled;
    }

    /** Check whether final polishing is enabled.
     * @return true if polishing is enabled
     */
    public boolean isPolish() {
        return polish;
    }

    /** Set the correction budget for the final active-set system.
     * After the initial polishing solve, the solver uses the same factors
     * for this many corrections of the unregularized active-set equations.
     * This budget is independent of ADMM refinement. The default is {@value #DEFAULT_POLISH_MAX}.
     * @param maximum positive number of polishing corrections
     * @throws MathIllegalArgumentException if the limit is less than one
     * @see #setPolish(boolean)
     */
    public void setPolishMax(final int maximum) {
        if (maximum < 1) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NUMBER_TOO_SMALL, maximum, 1);
        }
        polishMax = maximum;
    }

    /** Get the correction budget, even when polishing is disabled.
     * @return maximum number of polishing corrections
     */
    public int getPolishMax() {
        return polishMax;
    }

    /** Enable or disable reuse of a previous constrained solution on this solver.
     * When enabled, only the previous converged primal point and signed
     * multipliers are reused if the variable count and original constraint
     * count agree. Keep the same variable and constraint order across calls.
     * Each solve projects the starting point using the current coefficients,
     * bounds and initial penalty, and factors its own KKT matrix.
     * The default is {@code false}.
     * @param enabled whether to retain and reuse compatible solutions
     */
    public void setHotStart(final boolean enabled) {
        hotStart = enabled;
    }

    /** Check whether hot starts are enabled.
     * @return true if compatible solves may reuse the previous solution
     */
    public boolean isHotStart() {
        return hotStart;
    }
}
