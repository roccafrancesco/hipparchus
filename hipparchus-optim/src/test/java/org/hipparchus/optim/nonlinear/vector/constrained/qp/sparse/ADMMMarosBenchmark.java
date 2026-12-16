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

package org.hipparchus.optim.nonlinear.vector.constrained.qp.sparse;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

import org.hipparchus.dfp.Dfp;
import org.hipparchus.dfp.DfpField;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.optim.MaxIter;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.LagrangeSolution;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearBoundedConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.QuadraticFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPOption;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPSolver;

/** Shared execution and numerical verification of sparse Maros–Mészáros problems. */
final class ADMMMarosBenchmark {

    private ADMMMarosBenchmark() {
    }

    /** Time limit for one JVM, including parsing and independent verification. */
    private static final long TIMEOUT = 300L;

    /** Benchmark resource folder in hipparchus-optim. */
    private static final String DIRECTORY = "org.hipparchus.optim.nonlinear.vector.constrained.maros_meszaros";

    /** CSV fields emitted for each completed solve. */
    private static final String HEADER = "problem,n,m,gmres,status,residual_pass,absolute_pass,iterations,kkt_solves," +
            "numeric_factors,linear_corrections,second_corrections,primal,stationarity,primal_violation," +
            "primal_tol,dual_tol,objective,expected,objective_pass,solve_ms,nnz_H,nnz_A,equality_violation," +
            "inequality_violation,bounds_violation,complementarity,dual_violation,lambda_norm," +
            "objective_error,objective_limit,penalty_updates,factor_failures,eps_abs,eps_rel,max_iterations,result";

    /** Resolve resources from the module, repository root or test class path. */
    private static Path directory() throws IOException {
        for (String root : new String[] { "src/test/resources", "hipparchus-optim/src/test/resources",
                                          "target/test-classes", "." }) {
            final Path path = Path.of(root, DIRECTORY);
            if (Files.isDirectory(path)) {
                return path;
            }
        }
        throw new IOException("Missing benchmark directory " + DIRECTORY);
    }

    /** Select a fixed comparison set or every problem in the distribution. */
    private static Map<String, Path> problems(final Set<String> selection) throws IOException {
        final Map<String, Path> files = new TreeMap<>();
        try (Stream<Path> paths = Files.list(directory())) {
            for (Path file : paths.filter(Files::isRegularFile).toList()) {
                final String filename = file.getFileName().toString().toUpperCase(Locale.ROOT);
                // The repository marks AUG3D as QPS_SKIP for the dense solver.
                if (filename.matches(".+\\.(QPS(_SKIP)?|MPS|SIF)")) {
                    final String name = filename.substring(0, filename.lastIndexOf('.'));
                    if ((selection.isEmpty() || selection.contains(name)) && files.put(name, file) != null) {
                        throw new IOException("Duplicate QPS problem " + name);
                    }
                }
            }
        }
        return files;
    }

    /** Report benchmark failures without failing the build. */
    static void run(final int size, final Set<String> selection, final SparseADMMQPOption option) {
        try {
            writeReport(size, problems(selection), option);
        } catch (IOException | RuntimeException ex) {
            System.err.println("[ADMM " + size + "] Benchmark error: " + ex);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            System.err.println("[ADMM " + size + "] Benchmark interrupted");
        }
    }

    /** Record each result immediately so that a later failure cannot discard it. */
    private static void writeReport(final int size, final Map<String, Path> files,
                                    final SparseADMMQPOption option)
        throws IOException, InterruptedException {
        if (files.size() != size) {
            System.err.println("[ADMM " + size + "] Expected " + size + " problems, found " + files.size());
        }
        final Path output = Path.of("target", "maros");
        Files.createDirectories(output);
        final Path report = output.resolve("admm-" + size + ".csv");
        final boolean verbose = Boolean.getBoolean("qp.sparse.verbose");
        final String[] labels = HEADER.split(",");
        int failed = 0;
        try (BufferedWriter writer = Files.newBufferedWriter(report)) {
            writer.write(HEADER.replace(',', ';') + ";wall_seconds;timeout_seconds;rho_update_factor;" +
                         "refine_iteration;refine_max;polish;polish_max;sigma;rho;update_rho");
            writer.newLine();
            for (Map.Entry<String, Path> entry : files.entrySet()) {
                final String name = entry.getKey();
                final long start = System.nanoTime();
                String row;
                try {
                    row = execute(entry.getValue(), name, output.resolve(size + "-" + name + ".log"), option);
                } catch (IOException | RuntimeException ex) {
                    System.err.println("[ADMM " + size + "] " + name + " " + ex);
                    row = emptyRow(name, "ERROR");
                }
                final double wall = (System.nanoTime() - start) * 1.0e-9;
                final String result = row.substring(row.lastIndexOf(',') + 1);
                if (!"PASS".equals(result)) {
                    ++failed;
                }
                writer.write(row.replace(',', ';') + ";" + wall + ";" + TIMEOUT + ";" + option.getRhoUpdateFactor() +
                             ";" + option.isRefineIteration() + ";" + option.getRefineMax() +
                             ";" + option.isPolish() + ";" + option.getPolishMax() +
                             ";" + option.getSigma() + ";" + option.getRho() + ";" + option.updateRho());
                writer.newLine();
                writer.flush();
                if (verbose) {
                    printResult(size, name, result, wall, labels, row);
                }
            }
        }
        System.out.printf(Locale.ROOT, "[ADMM %d] passed=%d failed=%d report=%s%n",
                          size, files.size() - failed, failed, report);
    }

    /** Print the measured values with the same labels as the CSV report. */
    private static void printResult(final int size, final String name, final String result,
                                    final double wall, final String[] labels, final String row) {
        final String[] fields = row.split(",", -1);
        final StringBuilder detail = new StringBuilder();
        for (int i = 1; i < fields.length - 1; ++i) {
            if (!fields[i].isEmpty()) {
                detail.append(' ').append(labels[i]).append('=').append(fields[i]);
            }
        }
        System.out.printf(Locale.ROOT, "[ADMM %d] %s %s%s wall_seconds=%.3f%n", size, result, name, detail, wall);
    }

    /** Keep the CSV schema intact when a worker cannot return metrics. */
    private static String emptyRow(final String name, final String result) {
        return name + ",".repeat(HEADER.split(",").length - 1) + result;
    }

    /** Collect a single CSV record and retain worker diagnostics on error. */
    private static String execute(final Path file, final String name, final Path log,
                                  final SparseADMMQPOption option)
        throws IOException, InterruptedException {
        final String java = Path.of(System.getProperty("java.home"), "bin", "java").toString();
        final String cp = System.getProperty("surefire.test.class.path", System.getProperty("java.class.path"));
        final Process process = new ProcessBuilder(java, "-cp", cp, ADMMMarosBenchmark.class.getName(),
                file.toAbsolutePath().toString(), Double.toString(option.getEpsAbs()), Double.toString(option.getEpsRel()),
                Double.toString(option.getRhoUpdateFactor()), Boolean.toString(option.isGmresEnabled()),
                Boolean.toString(option.isRefineIteration()), Integer.toString(option.getRefineMax()),
                Boolean.toString(option.isPolish()), Integer.toString(option.getPolishMax()),
                Double.toString(option.getSigma()), Double.toString(option.getRho()),
                Boolean.toString(option.updateRho()))
                .redirectErrorStream(true).redirectOutput(log.toFile()).start();
        try {
            if (!process.waitFor(TIMEOUT, TimeUnit.SECONDS)) {
                return emptyRow(name, "TIMEOUT");
            }
            if (process.exitValue() == 0) {
                final String row;
                try (Stream<String> lines = Files.lines(log)) {
                    row = lines.filter(line -> line.toUpperCase(Locale.ROOT).startsWith(name + ","))
                               .findFirst().orElse("");
                }
                if (row.split(",").length == HEADER.split(",").length) {
                    Files.deleteIfExists(log);
                    return row;
                }
            }
            return emptyRow(name, "ERROR");
        } finally {
            if (process.isAlive()) {
                process.destroyForcibly().waitFor();
            }
        }
    }

    /** Solve one problem in an isolated JVM.
     * @param args QPS path, absolute and relative tolerances, penalty update factor
     * and optional GMRES, refinement, polishing, regularization and penalty settings
     * @throws IOException if the input cannot be read
     */
    public static void main(final String[] args) throws IOException {
        if (args.length != 4 && args.length != 5 && args.length != 12) {
            throw new IllegalArgumentException("Expected <file> <epsAbs> <epsRel> <rhoUpdateFactor> " +
                    "[gmres [refineIteration refineMax polish polishMax sigma rho updateRho]]");
        }
        final SparseADMMQPOption option = new SparseADMMQPOption();
        option.setEpsAbs(Double.parseDouble(args[1]));
        option.setEpsRel(Double.parseDouble(args[2]));
        option.setRhoUpdateFactor(Double.parseDouble(args[3]));
        if (args.length >= 5) {
            option.setGmresEnabled(Boolean.parseBoolean(args[4]));
        }
        if (args.length == 12) {
            option.setRefineIteration(Boolean.parseBoolean(args[5]));
            option.setRefineMax(Integer.parseInt(args[6]));
            option.setPolish(Boolean.parseBoolean(args[7]));
            option.setPolishingIteration(Integer.parseInt(args[8]));
            option.setSigma(Double.parseDouble(args[9]));
            option.setRho(Double.parseDouble(args[10]));
            option.setUpdateRho(Boolean.parseBoolean(args[11]));
        }
        System.out.println(solve(Path.of(args[0]), option));
    }

    /** Solve one problem and evaluate its residuals in extended precision. */
    private static String solve(final Path path, final SparseADMMQPOption opt) throws IOException {
        final int budget = 50000;
        final boolean gmres = opt.isGmresEnabled();
        final MarosMeszarosSparseProblemLoader.SparseProblem problem =
                new MarosMeszarosSparseProblemLoader().loadSparseProblem(path);
        final CompressedSparseColumnMatrix h = problem.h();
        final CompressedSparseColumnMatrix a = problem.a();
        final RealVector q = problem.q();
        final RealVector l = problem.l();
        final RealVector u = problem.u();
        final int n = h.getColumnDimension();
        final int m = a.getRowDimension();
        final double constant = problem.constant();
        final double expected = problem.expected();
        final double objectiveTolerance = problem.objectiveTolerance();
        final double epsAbs = opt.getEpsAbs();
        final double epsRel = opt.getEpsRel();
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final long start = System.nanoTime();
        final LagrangeSolution sol = solver.optimize(new ObjectiveFunction(new QuadraticFunction(h, q, constant)),
                new LinearBoundedConstraint(a, l, u), new MaxIter(budget), opt);
        final double ms = (System.nanoTime() - start) * 1.0e-6;
        final RealVector z = solver.getLastProjectedPoint();
        final DfpField f = new DfpField(40);
        final Dfp[] x = extended(f, sol.getX());
        final Dfp[] y = extended(f, sol.getLambda());
        final Dfp[] zp = extended(f, z);
        final Dfp[] ax = multiply(f, a, x, false);
        final Dfp[] hx = multiply(f, h, x, false);
        final Dfp[] aty = multiply(f, a, y, true);
        final double pt = epsAbs + epsRel * Math.max(norm(ax), norm(zp));
        final double dt = epsAbs + epsRel * Math.max(norm(hx), Math.max(q.getLInfNorm(), norm(aty)));
        double rp = 0.0;
        double rd = 0.0;
        double equality = 0.0;
        double inequality = 0.0;
        double bounds = 0.0;
        double complementarity = 0.0;
        double dualViolation = 0.0;
        for (int i = 0; i < m; ++i) {
            rp = Math.max(rp, ax[i].subtract(zp[i]).abs().toDouble());
            final double lower = l.getEntry(i);
            final double upper = u.getEntry(i);
            final boolean hasLower = Double.isFinite(lower);
            final boolean hasUpper = Double.isFinite(upper);
            final Dfp lo = hasLower ? ax[i].subtract(f.newDfp(lower)) : f.getZero();
            final Dfp hi = hasUpper ? f.newDfp(upper).subtract(ax[i]) : f.getZero();
            final double violation = Math.max(0.0, -Math.min(lo.toDouble(), hi.toDouble()));
            if (i >= m - n) {
                bounds = Math.max(bounds, violation);
            } else if (lower == upper) {
                equality = Math.max(equality, violation);
            } else {
                inequality = Math.max(inequality, violation);
            }
            // Signed multipliers are negative at a lower bound and positive at an upper bound.
            if (lower != upper) {
                final boolean positive = sol.getLambda().getEntry(i) > 0;
                if (positive ? hasUpper : hasLower) {
                    complementarity = Math.max(complementarity, y[i].multiply(positive ? hi : lo).abs().toDouble());
                } else {
                    dualViolation = Math.max(dualViolation, y[i].abs().toDouble());
                }
            }
        }
        final double feasibility = Math.max(bounds, Math.max(equality, inequality));
        for (int i = 0; i < n; ++i) {
            rd = Math.max(rd, hx[i].add(f.newDfp(q.getEntry(i))).add(aty[i]).abs().toDouble());
        }
        final boolean certificate = rp <= pt && rd <= dt && feasibility <= pt;
        final double error = Math.abs(sol.getValue() - expected);
        final double limit = objectiveTolerance * (1.0 + Math.abs(expected));
        final boolean objectivePass = error <= limit;
        final int total = solver.getIterations() + solver.getLinearCorrections();
        final String result = !solver.isConverged() ? "FAIL_SOLVER" :
                              !certificate ? "FAIL_RESIDUAL" : !objectivePass ? "FAIL_OBJECTIVE" : "PASS";
        final String name = path.getFileName().toString();
        return String.format(Locale.ROOT,
                "%s,%d,%d,%b,%s,%b,%b,%d,%d,%d,%d,%d,%s,%s,%s,%s,%s,%s,%s,%b,%.3f," +
                "%d,%d,%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%s,%s,%d,%s",
                name.substring(0, name.lastIndexOf('.')), n, m, gmres,
                solver.getTerminationStatus(), certificate, Math.max(feasibility, Math.max(rp, rd)) <= epsAbs,
                solver.getIterations(), total, solver.getNumericFactors(), solver.getLinearCorrections(),
                solver.getSecondCorrections(), rp, rd, feasibility, pt, dt, sol.getValue(), expected,
                objectivePass, ms, h.getStoredEntryCount(), a.getStoredEntryCount(), equality, inequality,
                bounds, complementarity, dualViolation, sol.getLambda().getLInfNorm(), error, limit,
                solver.getPenaltyUpdates(), solver.getFactorFailures(), epsAbs, epsRel, budget, result);
    }

    /** Convert the returned double values to extended precision for independent verification. */
    private static Dfp[] extended(final DfpField f, final RealVector v) {
        final Dfp[] out = new Dfp[v.getDimension()];
        for (int i = 0; i < out.length; ++i) { out[i] = f.newDfp(v.getEntry(i)); }
        return out;
    }

    /** Evaluate an original, unregularized sparse matrix product in extended precision. */
    private static Dfp[] multiply(final DfpField f, final CompressedSparseColumnMatrix a,
                                  final Dfp[] x, final boolean transpose) {
        final int n = a.getColumnDimension();
        final Dfp[] out = new Dfp[transpose ? n : a.getRowDimension()];
        Arrays.fill(out, f.getZero());
        a.forEachStoredEntry((row, column, value) -> {
            final int target = transpose ? column : row;
            final int source = transpose ? row : column;
            out[target] = out[target].add(f.newDfp(value).multiply(x[source]));
        });
        return out;
    }

    /** Return the infinity norm of an extended precision vector. */
    private static double norm(final Dfp[] v) {
        double max = 0.0;
        for (final Dfp t : v) { max = Math.max(max, t.abs().toDouble()); }
        return max;
    }
}
