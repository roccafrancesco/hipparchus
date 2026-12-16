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
 * <p>Configures convergence tolerances, regularization, individual penalty
 * updates, linear correction and polishing. The solver requires unit relaxation.
 * Scaling and infeasibility detection are not supported.</p>
 * @since 5.1
 */
public class SparseADMMQPOption implements OptimizationData {

    /** Default flag for iterative refinement of the ADMM linear systems. */
    public static final boolean DEFAULT_REFINE_ITERATION = true;

    /** Maximum number of correction solves per ADMM right-hand side by default. */
    public static final int DEFAULT_REFINE_MAX = 10;

    /** Initial penalty shared by all constraint rows by default. */
    public static final double DEFAULT_RHO = 0.1;

    /** Default absolute convergence tolerance. */
    public static final double DEFAULT_EPS_ABS = 1.0e-9;

    /** Default relative convergence tolerance. */
    public static final double DEFAULT_EPS_REL = 1.0e-12;

    /** Default value of the infeasibility tolerance option. Infeasibility detection is not supported. */
    public static final double DEFAULT_EPS_INFEASIBLE = 1.0e-7;

    /** Default positive proximal regularization parameter. */
    public static final double DEFAULT_SIGMA = 1.0e-6;

    /** Unit relaxation factor required by the optimizer. */
    public static final double DEFAULT_ALPHA = 1.0;

    /** Required problem scaling flag (scaling is not supported). */
    public static final boolean DEFAULT_SCALING = false;

    /** Default scaling iteration limit option (not used). */
    public static final int DEFAULT_SCALING_MAX_ITERATION = 10;

    /** Default flag for individual penalty adaptation. */
    public static final boolean DEFAULT_RHO_UPDATE = true;

    /** Default multiplier for individual penalty updates. */
    public static final double DEFAULT_RHO_UPDATE_FACTOR = 500.0;

    /** Initial upper penalty bound required by the optimizer. */
    public static final double DEFAULT_RHO_MAX = 1.0e8;

    /** Reciprocal of the initial upper penalty bound. */
    public static final double DEFAULT_RHO_MIN = 1.0e-8;

    /** Required limit option for penalty updates (no separate limit). */
    public static final int DEFAULT_MAX_RHO_ITERATION = Integer.MAX_VALUE;

    /** Default flag for optional solution polishing after convergence. */
    public static final boolean DEFAULT_POLISH = true;

    /** Default value of the polishing flag. */
    public static final boolean DEFAULT_POLISHING = DEFAULT_POLISH;

    /** Default number of corrections after the initial polishing solve. */
    public static final int DEFAULT_POLISH_MAX = 3;

    /** Default number of iterative refinement steps in the polishing solve. */
    public static final int DEFAULT_POLISHING_ITERATION = DEFAULT_POLISH_MAX;

    /** Whether to refine the ADMM linear systems. */
    private boolean refineIteration;

    /** Limit on correction solves per ADMM right-hand side. */
    private int refineMax;

    /** Initial penalty shared by all constraint rows. */
    private double rho;

    /** Absolute convergence tolerance. */
    private double epsAbs;

    /** Relative convergence tolerance. */
    private double epsRel;

    /** Whether the optional second-direction GMRES correction is enabled. */
    private boolean gmresEnabled;

    /** Whether to retain the solved constrained QP for the next call. */
    private boolean hotStart;

    /** Infeasibility tolerance option (not used). */
    private double epsInfeasible;

    /** Positive proximal regularization parameter. */
    private double sigma;

    /** Relaxation factor option (unit relaxation required). */
    private double alpha;

    /** Problem scaling flag (must be false). */
    private boolean scaling;

    /** Scaling iteration limit option (not used). */
    private int scaleMaxIteration;

    /** Individual penalty adaptation flag. */
    private boolean updateRho;

    /** Multiplier for active constraints and divisor for inactive constraints. */
    private double rhoUpdateFactor;

    /** Initial upper penalty bound option. */
    private double rhoMax;

    /** Initial lower penalty bound option. */
    private double rhoMin;

    /** Penalty update limit option. */
    private int maxRhoIteration;

    /** Whether to attempt final polishing after ADMM convergence. */
    private boolean polishing;

    /** Number of iterative refinement steps in the polishing solve. */
    private int polishingIteration;

    /** Construct options with default values.
     */
    public SparseADMMQPOption() {
        refineIteration    = DEFAULT_REFINE_ITERATION;
        refineMax          = DEFAULT_REFINE_MAX;
        rho                = DEFAULT_RHO;
        epsAbs             = DEFAULT_EPS_ABS;
        epsRel             = DEFAULT_EPS_REL;
        epsInfeasible      = DEFAULT_EPS_INFEASIBLE;
        sigma              = DEFAULT_SIGMA;
        alpha              = DEFAULT_ALPHA;
        scaling            = DEFAULT_SCALING;
        scaleMaxIteration  = DEFAULT_SCALING_MAX_ITERATION;
        updateRho          = DEFAULT_RHO_UPDATE;
        rhoUpdateFactor    = DEFAULT_RHO_UPDATE_FACTOR;
        rhoMax             = DEFAULT_RHO_MAX;
        rhoMin             = DEFAULT_RHO_MIN;
        maxRhoIteration    = DEFAULT_MAX_RHO_ITERATION;
        polishing          = DEFAULT_POLISH;
        polishingIteration = DEFAULT_POLISHING_ITERATION;
    }

    /** Enable or disable iterative refinement of the ADMM linear systems.
     * Disabling it also suppresses GMRES. The linear residual is always
     * measured, and final polishing is controlled independently.
     * @param enabled whether to attempt correction solves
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

    /** Set the maximum number of correction solves for each ADMM right-hand side.
     * The direct solve does not count towards this limit. A trial is retained
     * only if its residual norm decreases strictly.
     * @param maximum positive correction limit
     * @throws MathIllegalArgumentException if the limit is less than one
     */
    public void setRefineMax(final int maximum) {
        if (maximum < 1) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NUMBER_TOO_SMALL, maximum, 1);
        }
        refineMax = maximum;
    }

    /** Get the configured correction limit, even when refinement is disabled.
     * @return maximum number of correction solves per ADMM right-hand side
     */
    public int getRefineMax() {
        return refineMax;
    }

    /** Set the common initial penalty for all constraints.
     * A cold start initializes the penalty matrix to rho times the identity.
     * Individual penalties may subsequently evolve if adaptation is enabled.
     * @param rho positive finite penalty with a finite reciprocal
     * @throws MathIllegalArgumentException if the penalty is invalid
     * @see #setUpdateRho(boolean)
     * @see #setRhoUpdateFactor(double)
     */
    public void setRho(final double rho) {
        if (!(rho > 0.0) || !Double.isFinite(rho) || !Double.isFinite(1.0 / rho)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid initial penalty");
        }
        this.rho = rho;
    }

    /** Get the initial penalty shared by all constraints.
     * @return initial penalty before any individual updates
     */
    public double getRho() {
        return rho;
    }

    /** Set the infeasibility tolerance option. The optimizer requires the default value.
     * @param epsInfeasible infeasibility tolerance option
     */
    public void setEpsInfeasible(final double epsInfeasible) {
        this.epsInfeasible = epsInfeasible;
    }

    /** Get the infeasibility tolerance option.
     * @return infeasibility tolerance option
     */
    public double getEpsInfeasible() {
        return epsInfeasible;
    }

    /** Set the initial proximal regularization parameter.
     * @param sigma positive finite proximal regularization parameter
     * @throws MathIllegalArgumentException if the parameter is invalid
     */
    public void setSigma(final double sigma) {
        if (!(sigma > 0.0) || !Double.isFinite(sigma)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid proximal regularization");
        }
        this.sigma = sigma;
    }

    /** Get the initial proximal regularization parameter.
     * @return positive finite proximal regularization parameter
     */
    public double getSigma() {
        return sigma;
    }

    /** Set the relaxation factor option. The optimizer requires unit relaxation.
     * @param alpha relaxation factor
     */
    public void setAlpha(final double alpha) {
        this.alpha = alpha;
    }

    /** Get the relaxation factor option.
     * @return relaxation factor
     */
    public double getAlpha() {
        return alpha;
    }

    /** Set the problem scaling flag. The optimizer requires false.
     * @param scaling requested scaling flag
     */
    public void setScaling(final boolean scaling) {
        this.scaling = scaling;
    }

    /** Get the problem scaling flag.
     * @return requested scaling flag
     */
    public boolean isScaling() {
        return scaling;
    }

    /** Set the scaling iteration limit option (not used by the optimizer).
     * @param scaleMaxIteration scaling iteration limit option
     */
    public void setScaleMaxIteration(final int scaleMaxIteration) {
        this.scaleMaxIteration = scaleMaxIteration;
    }

    /** Get the scaling iteration limit option.
     * @return scaling iteration limit option
     */
    public int getScaleMaxIteration() {
        return scaleMaxIteration;
    }

    /** Enable or disable individual penalty adaptation.
     * @param updateRho whether to adapt the individual penalties
     */
    public void setUpdateRho(final boolean updateRho) {
        this.updateRho = updateRho;
    }

    /** Check whether individual penalty adaptation is enabled.
     * @return true if individual penalties may be updated
     */
    public boolean updateRho() {
        return updateRho;
    }

    /** Set the factor used to multiply active penalties and divide inactive penalties.
     * @param factor finite factor greater than one
     * @throws MathIllegalArgumentException if the factor is invalid
     */
    public void setRhoUpdateFactor(final double factor) {
        if (!Double.isFinite(factor) || factor <= 1.0) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Penalty update factor must be finite and greater than one");
        }
        rhoUpdateFactor = factor;
    }

    /** Get the individual penalty update factor.
     * @return penalty update factor
     */
    public double getRhoUpdateFactor() {
        return rhoUpdateFactor;
    }

    /** Set the initial lower penalty bound option. The optimizer requires the default value.
     * @param rhoMin initial lower penalty bound
     */
    public void setRhoMin(final double rhoMin) {
        this.rhoMin = rhoMin;
    }

    /** Get the initial lower penalty bound option.
     * @return initial lower penalty bound
     */
    public double getRhoMin() {
        return rhoMin;
    }

    /** Set the initial upper penalty bound option. The optimizer requires the default value.
     * @param rhoMax initial upper penalty bound
     */
    public void setRhoMax(final double rhoMax) {
        this.rhoMax = rhoMax;
    }

    /** Get the initial upper penalty bound option.
     * @return initial upper penalty bound
     */
    public double getRhoMax() {
        return rhoMax;
    }

    /** Set the penalty update limit option. The optimizer requires the default value.
     * @param maxRhoIteration penalty update limit option
     */
    public void setMaxRhoIteration(final int maxRhoIteration) {
        this.maxRhoIteration = maxRhoIteration;
    }

    /** Get the penalty update limit option.
     * @return penalty update limit option
     */
    public int getMaxRhoIteration() {
        return maxRhoIteration;
    }

    /** Enable or disable final active-set polishing independently of ADMM refinement.
     * @param enabled whether to attempt polishing after convergence
     */
    public void setPolish(final boolean enabled) {
        polishing = enabled;
    }

    /** Check whether to attempt final active-set polishing.
     * @return true if polishing is enabled
     */
    public boolean isPolish() {
        return polishing;
    }

    /** Set the correction limit for the final active-set solve.
     * The initial solve is separate from these corrections. All solves
     * use the same sparse factors.
     * @param maximum positive correction limit
     * @throws MathIllegalArgumentException if the limit is less than one
     */
    public void setPolishMax(final int maximum) {
        if (maximum < 1) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NUMBER_TOO_SMALL, maximum, 1);
        }
        polishingIteration = maximum;
    }

    /** Get the correction limit for the final active-set solve.
     * @return number of corrections following the initial solve
     * @see #setPolishingIteration(int)
     */
    public int getPolishMax() {
        return polishingIteration;
    }

    /**
     * Enable or disable final active-set polishing after ADMM convergence.
     * A candidate is retained only if it preserves the original QP tolerances
     * and decreases the maximum KKT error normalized by the initial tolerances.
     * @param polishing whether to attempt polishing after a SOLVED termination
     */
    public void setPolishing(final boolean polishing) {
        setPolish(polishing);
    }

    /** Get the solution polishing flag.
     * @return true if final polishing is enabled
     */
    public boolean isPolishing() {
        return isPolish();
    }

    /** Set the number of refinement steps in the final polishing solve.
     * The same sparse factors are used for the initial solve and all corrections.
     * @param polishingIteration nonnegative number of correction solves
     * @throws MathIllegalArgumentException if the number is negative
     */
    public void setPolishingIteration(final int polishingIteration) {
        if (polishingIteration < 0) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid polishing iteration count");
        }
        this.polishingIteration = polishingIteration;
    }

    /** Get the number of refinement steps in the final polishing solve.
     * @return nonnegative number of correction solves
     */
    public int getPolishIteration() {
        return getPolishMax();
    }

    /**
     * Get the absolute convergence tolerance.
     * @return absolute convergence tolerance
     */
    public double getEpsAbs() {
        return epsAbs;
    }

    /**
     * Set the absolute convergence tolerance. The linear correction threshold
     * is one tenth of the larger of this value and the relative tolerance
     * times the infinity norm of the KKT right-hand side.
     * @param eps positive finite absolute tolerance
     * @throws MathIllegalArgumentException if the tolerance is invalid
     */
    public void setEpsAbs(final double eps) {
        if (!(eps > 0.0) || !Double.isFinite(eps)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid absolute tolerance");
        }
        epsAbs = eps;
    }

    /**
     * Get the relative convergence tolerance.
     * @return relative convergence tolerance
     */
    public double getEpsRel() {
        return epsRel;
    }

    /**
     * Set the relative convergence tolerance. This also scales the linear
     * correction threshold by the infinity norm of the KKT right-hand side.
     * A zero value selects absolute criteria for both the QP and its linear solves.
     * @param eps nonnegative finite relative tolerance
     * @throws MathIllegalArgumentException if the tolerance is invalid
     */
    public void setEpsRel(final double eps) {
        if (!(eps >= 0.0) || !Double.isFinite(eps)) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE,
                                                   "Invalid relative tolerance");
        }
        epsRel = eps;
    }

    /**
     * Check whether the optional GMRES(2) correction is enabled.
     * @return true if the second-direction correction may be attempted
     */
    public boolean isGmresEnabled() {
        return gmresEnabled;
    }

    /**
     * Select the refinement strategy for the ADMM linear systems.
     * When refinement is enabled, the default strategy uses successive LDL
     * corrections. GMRES uses one LDL correction and an optional second
     * direction when the limit permits it. This setting has no effect when
     * refinement is disabled and does not affect final polishing.
     * @param enabled whether to use GMRES(2) if the first correction is insufficient
     */
    public void setGmresEnabled(final boolean enabled) {
        gmresEnabled = enabled;
    }

    /**
     * Enable reuse of the last solved constrained problem on the same optimizer.
     * Enable this option before the first optimization in a sequence. The first
     * solve initializes the cache. Disabling reuse clears it on the next solve.
     * @param enabled whether to enable hot starts (default false)
     * @see SparseADMMQPSolver#isFactorizationReused()
     */
    public void setHotStart(final boolean enabled) {
        hotStart = enabled;
    }

    /**
     * Check whether hot starts are enabled.
     * @return true if a compatible primal-dual state may be reused
     */
    public boolean isHotStart() {
        return hotStart;
    }
}
