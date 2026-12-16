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

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealVector;

/**
 * Load continuous quadratic problems in Maros–Mészáros QPS format.
 * <p>The Hessian and constraint matrix are assembled in compressed sparse
 * column format. Two-sided constraints and variable bounds are retained
 * without dense matrix materialization.</p>
 */
final class MarosMeszarosSparseProblemLoader {

    /**
     * Loaded quadratic programming problem.
     * @param h symmetric Hessian
     * @param a constraint matrix
     * @param q linear objective coefficients
     * @param l lower constraint bounds
     * @param u upper constraint bounds
     * @param constant objective constant
     * @param expected reference objective value
     * @param objectiveTolerance tolerance for comparison with the reference objective
     */
    record SparseProblem(CompressedSparseColumnMatrix h, CompressedSparseColumnMatrix a,
                         RealVector q, RealVector l, RealVector u,
                         double constant, double expected, double objectiveTolerance) { }

    /**
     * Stream QPS columns into the CSC builder. Only the current input column
     * is buffered to sum repeated row coefficients before insertion.
     */
    private static final class Columns {
        private final CompressedSparseColumnMatrix.Builder builder;
        private final Map<Integer, Double> entries = new LinkedHashMap<>();
        private final boolean symmetric;
        /** Only mixed-triangle inputs need a record of previously emitted pairs. */
        private final Set<Long> emitted;
        private int column = -1;

        Columns(final int rows, final int columns, final boolean symmetric, final boolean mixed) {
            builder = CompressedSparseColumnMatrix.builder(rows, columns);
            this.symmetric = symmetric;
            emitted = mixed ? new HashSet<>() : null;
        }

        void add(final int row, final int col, final double value) {
            if (column != col) {
                flush();
                column = col;
            }
            entries.merge(row, value, Double::sum);
        }

        private void flush() {
            entries.forEach((row, value) -> {
                if (emitted != null && row != column && value != 0.0) {
                    final long key = ((long) Math.min(row, column) << 32) | Math.max(row, column);
                    if (!emitted.add(key)) {
                        return;
                    }
                }
                if (value != 0.0) {
                    builder.add(row, column, value);
                    if (symmetric && row != column) {
                        builder.add(column, row, value);
                    }
                }
            });
            entries.clear();
        }

        CompressedSparseColumnMatrix build() {
            flush();
            return builder.build();
        }
    }

    /**
     * Load a QPS problem directly into sparse matrices and vectors.
     * @param file QPS file
     * @return loaded problem
     * @throws IOException if the problem or its metadata cannot be read
     */
    SparseProblem loadSparseProblem(final Path file) throws IOException {
        final ProblemLayout layout = scanLayout(file);
        final int n = layout.varIndex.size();
        final int m = layout.constraintRowCount;
        final Columns rowA = new Columns(Math.addExact(m, n), n, false, false);
        final Columns hessian = new Columns(n, n, true, layout.upper && layout.lower);
        final double[] c = new double[n];
        final double[] rhs = new double[m];
        final double[] ranges = new double[m];
        final double[] lb = new double[n];
        final double[] ub = new double[n];
        final double[] obj = { -0.0 };
        final boolean[] rhsSeen = new boolean[m];
        final boolean[] rangesSeen = new boolean[m];
        Arrays.fill(ub, Double.POSITIVE_INFINITY);
        parseAndFill(file, layout, c, rowA, rhs, rhsSeen, ranges, rangesSeen, hessian, lb, ub, obj);
        final int total = m + n;
        final double[] l = new double[total];
        final double[] u = new double[total];
        Arrays.fill(l, Double.NEGATIVE_INFINITY);
        Arrays.fill(u, Double.POSITIVE_INFINITY);
        for (Map.Entry<String, Integer> entry : layout.constraintRowIndex.entrySet()) {
            final int r = entry.getValue();
            final char type = layout.rows.get(entry.getKey());
            final double b = rhsSeen[r] ? rhs[r] : 0.0;
            if (type == 'E' || type == 'G') {
                l[r] = b;
            }
            if (type == 'E' || type == 'L') {
                u[r] = b;
            }
            if (rangesSeen[r]) {
                final double abs = Math.abs(ranges[r]);
                if (type == 'G' || (type == 'E' && ranges[r] >= 0.0)) {
                    l[r] = b;
                    u[r] = b + abs;
                } else if (type == 'L' || type == 'E') {
                    l[r] = b - abs;
                    u[r] = b;
                }
            }
        }
        System.arraycopy(lb, 0, l, m, n);
        System.arraycopy(ub, 0, u, m, n);
        for (int j = 0; j < n; ++j) {
            rowA.add(m + j, j, 1.0);
        }
        final String name = file.getFileName().toString().replaceFirst("(?i)\\.(QPS(_SKIP)?|SIF|MPS)$", "");
        final double expected = referenceObjective(file.toAbsolutePath().getParent(), name);
        return new SparseProblem(hessian.build(), rowA.build(),
                                 new ArrayRealVector(c, false), new ArrayRealVector(l, false),
                                 new ArrayRealVector(u, false), obj[0], expected, 1.0e-5);
    }

    private ProblemLayout scanLayout(final Path file) throws IOException {
        final ProblemLayout layout = new ProblemLayout();
        String section = "";

        try (BufferedReader reader = Files.newBufferedReader(file)) {
            String line;
            while ((line = reader.readLine()) != null) {
                final String rawLine = line;
                final String trimmed = rawLine.trim();
                if (trimmed.isEmpty() || trimmed.startsWith("*") || trimmed.startsWith("&")) {
                    continue;
                }

                final String nextSection = parseSectionHeader(rawLine, trimmed);
                if (nextSection != null) {
                    section = nextSection;
                    if ("OBJNAME".equals(section)) {
                        final String[] headerTokens = parseDataTokens(rawLine);
                        if (headerTokens.length > 1) {
                            layout.objectiveRow = headerTokens[1];
                        }
                    }
                    if ("ENDATA".equals(section)) {
                        break;
                    }
                    continue;
                }

                if ("ROWS".equals(section) && shouldUseFixedFormat(rawLine, section, parseDataTokens(rawLine))) {
                    layout.fixedFormat = true;
                }

                final String[] tokens = parseDataTokens(rawLine, section, layout.fixedFormat);
                if ("ROWS".equals(section)) {
                    if (tokens.length >= 2) {
                        final char type = Character.toUpperCase(tokens[0].charAt(0));
                        final String name = tokens[1];
                        layout.rows.put(name, type);
                        if (type == 'N' && layout.objectiveRow == null) {
                            layout.objectiveRow = name;
                        }
                    }
                } else if ("OBJNAME".equals(section)) {
                    parseObjectiveName(layout, tokens);
                } else if ("COLUMNS".equals(section)) {
                    if (tokens.length > 0 && !(tokens.length >= 2 && "'MARKER'".equalsIgnoreCase(tokens[1]))) {
                        layout.addVariable(tokens[0]);
                    }
                } else if ("BOUNDS".equals(section)) {
                    final int varToken = boundVariableTokenIndex(tokens);
                    if (varToken >= 0) {
                        layout.addVariable(tokens[varToken]);
                    }
                } else if ("QUADOBJ".equals(section) || "QMATRIX".equals(section) || "DMATRIX".equals(section)) {
                    if (tokens.length >= 1) {
                        layout.addVariable(tokens[0]);
                    }
                    for (int i = 1; i + 1 < tokens.length; i += 2) {
                        layout.addVariable(tokens[i]);
                        final int col = layout.varIndex.get(tokens[0]);
                        final int row = layout.varIndex.get(tokens[i]);
                        layout.upper |= row < col;
                        layout.lower |= row > col;
                    }
                }
            }
        }

        for (Map.Entry<String, Character> row : layout.rows.entrySet()) {
            final String rowName = row.getKey();
            final char rowType = row.getValue();
            if (rowName.equals(layout.objectiveRow) || rowType == 'N') {
                continue;
            }
            if (rowType == 'E' || rowType == 'G' || rowType == 'L') {
                layout.constraintRowIndex.put(rowName, layout.constraintRowCount++);
            }
        }

        return layout;
    }

    private void parseAndFill(final Path file,
                              final ProblemLayout layout,
                              final double[] c,
                              final Columns rowA,
                              final double[] rhs,
                              final boolean[] rhsSeen,
                              final double[] ranges,
                              final boolean[] rangesSeen,
                              final Columns hessian,
                              final double[] lb,
                              final double[] ub,
                              final double[] objectiveConstant) throws IOException {
        String section = "";

        try (BufferedReader reader = Files.newBufferedReader(file)) {
            String line;
            while ((line = reader.readLine()) != null) {
                final String rawLine = line;
                final String trimmed = rawLine.trim();
                if (trimmed.isEmpty() || trimmed.startsWith("*") || trimmed.startsWith("&")) {
                    continue;
                }

                final String nextSection = parseSectionHeader(rawLine, trimmed);
                if (nextSection != null) {
                    section = nextSection;
                    if ("ENDATA".equals(section)) {
                        break;
                    }
                    continue;
                }

                final String[] tokens = parseDataTokens(rawLine, section, layout.fixedFormat);
                if (tokens.length == 0) {
                    continue;
                }

                if ("COLUMNS".equals(section)) {
                    parseColumnsLine(layout, tokens, c, rowA);
                } else if ("RHS".equals(section)) {
                    parseRhsLine(layout, tokens, rhs, rhsSeen, objectiveConstant);
                } else if ("RANGES".equals(section)) {
                    parseRangesLine(layout, tokens, ranges, rangesSeen);
                } else if ("BOUNDS".equals(section)) {
                    parseBoundsLine(layout, tokens, lb, ub);
                } else if ("QUADOBJ".equals(section) || "QMATRIX".equals(section) || "DMATRIX".equals(section)) {
                    parseQuadraticLine(layout, tokens, hessian);
                }
            }
        }
    }

    private void parseColumnsLine(final ProblemLayout layout,
                                  final String[] tokens,
                                  final double[] c,
                                  final Columns rowA) {
        if (tokens.length < 3 || (tokens.length >= 2 && "'MARKER'".equalsIgnoreCase(tokens[1]))) {
            return;
        }

        final Integer varIndex = layout.varIndex.get(tokens[0]);
        if (varIndex == null) {
            return;
        }

        for (int i = 1; i + 1 < tokens.length; i += 2) {
            final String row = tokens[i];
            final Double valueObj = tryParseDouble(tokens[i + 1]);
            if (valueObj == null) {
                continue;
            }
            final double value = valueObj;
            if (row.equals(layout.objectiveRow)) {
                c[varIndex] += value;
                continue;
            }
            final Integer rowIndex = layout.constraintRowIndex.get(row);
            if (rowIndex == null) {
                continue;
            }
            rowA.add(rowIndex, varIndex, value);
        }
    }

    private void parseRhsLine(final ProblemLayout layout,
                              final String[] tokens,
                              final double[] rhs,
                              final boolean[] rhsSeen,
                              final double[] objectiveConstant) {
        // An optional set name precedes the row/value pairs.
        for (int i = tokens.length % 2; i + 1 < tokens.length; i += 2) {
            final String row = tokens[i];
            final Double valueObj = tryParseDouble(tokens[i + 1]);
            if (valueObj == null) {
                continue;
            }
            final double value = valueObj;
            if (row.equals(layout.objectiveRow)) {
                objectiveConstant[0] = -value;
                continue;
            }
            final Integer rowIndex = layout.constraintRowIndex.get(row);
            if (rowIndex != null) {
                rhs[rowIndex] = value;
                rhsSeen[rowIndex] = true;
            }
        }
    }

    private void parseRangesLine(final ProblemLayout layout,
                                 final String[] tokens,
                                 final double[] ranges,
                                 final boolean[] rangesSeen) {
        // An optional set name precedes the row/value pairs.
        for (int i = tokens.length % 2; i + 1 < tokens.length; i += 2) {
            final String row = tokens[i];
            final Double valueObj = tryParseDouble(tokens[i + 1]);
            if (valueObj == null) {
                continue;
            }
            final Integer rowIndex = layout.constraintRowIndex.get(row);
            if (rowIndex != null) {
                ranges[rowIndex] = valueObj;
                rangesSeen[rowIndex] = true;
            }
        }
    }

    private void parseBoundsLine(final ProblemLayout layout,
                                 final String[] tokens,
                                 final double[] lb,
                                 final double[] ub) {
        final int varToken = boundVariableTokenIndex(tokens);
        if (varToken < 0) {
            return;
        }
        final Integer varIndex = layout.varIndex.get(tokens[varToken]);
        if (varIndex == null) {
            return;
        }

        final String type = tokens[0].toUpperCase(Locale.ROOT);
        final int valueToken = boundValueTokenIndex(tokens, type);
        final Double parsed = valueToken >= 0 ? tryParseDouble(tokens[valueToken]) : Double.valueOf(0.0);
        final double value = parsed == null ? 0.0 : parsed;
        final int j = varIndex;
        if ("LO".equals(type)) {
            lb[j] = value;
        } else if ("UP".equals(type)) {
            ub[j] = value;
        } else if ("FX".equals(type)) {
            lb[j] = value;
            ub[j] = value;
        } else if ("FR".equals(type)) {
            lb[j] = Double.NEGATIVE_INFINITY;
            ub[j] = Double.POSITIVE_INFINITY;
        } else if ("MI".equals(type)) {
            lb[j] = Double.NEGATIVE_INFINITY;
            if (!Double.isFinite(ub[j])) {
                ub[j] = 0.0;
            }
        } else if ("PL".equals(type)) {
            ub[j] = Double.POSITIVE_INFINITY;
        } else if ("BV".equals(type)) {
            lb[j] = 0.0;
            ub[j] = 1.0;
        } else if ("LI".equals(type)) {
            lb[j] = value;
        } else if ("UI".equals(type)) {
            ub[j] = value;
        }
    }

    private int boundVariableTokenIndex(final String[] tokens) {
        if (tokens.length < 2) {
            return -1;
        }
        if (tokens.length == 2) {
            return 1;
        }
        final String type = tokens[0].toUpperCase(Locale.ROOT);
        return tokens.length == 3 && boundTypeRequiresValue(type) ? 1 : 2;
    }

    private int boundValueTokenIndex(final String[] tokens, final String type) {
        if (tokens.length > 3) {
            return 3;
        }
        return tokens.length == 3 && boundTypeRequiresValue(type) ? 2 : -1;
    }

    private boolean boundTypeRequiresValue(final String type) {
        return "LO".equals(type) ||
               "UP".equals(type) ||
               "FX".equals(type) ||
               "LI".equals(type) ||
               "UI".equals(type);
    }

    private void parseObjectiveName(final ProblemLayout layout, final String[] tokens) {
        if (tokens.length > 0) {
            layout.objectiveRow = tokens[0];
        }
    }

    private void parseQuadraticLine(final ProblemLayout layout,
                                    final String[] tokens,
                                    final Columns hessian) {
        if (tokens.length < 3) {
            return;
        }
        final Integer i = layout.varIndex.get(tokens[0]);
        if (i == null) {
            return;
        }

        for (int k = 1; k + 1 < tokens.length; k += 2) {
            final Integer j = layout.varIndex.get(tokens[k]);
            if (j == null) {
                continue;
            }
            final Double valueObj = tryParseDouble(tokens[k + 1]);
            if (valueObj != null) {
                hessian.add(j, i, valueObj);
            }
        }
    }

    /** Read the OPT column of the requested problem from the distribution table. */
    private double referenceObjective(final Path directory, final String name) throws IOException {
        final Path metadata = resolveMetadataPath(directory);
        if (metadata == null) {
            throw new IOException("Missing 00README.QP in " + directory);
        }
        final String key = canonicalProblemKey(name);
        try (BufferedReader reader = Files.newBufferedReader(metadata)) {
            boolean inTable = false;
            String line;
            while ((line = reader.readLine()) != null) {
                final String trimmed = line.trim();
                if (!inTable) {
                    inTable = trimmed.startsWith("NAME") && trimmed.contains("QNZ") && trimmed.contains("OPT");
                } else if (trimmed.startsWith("Acknowledgements")) {
                    break;
                } else {
                    final String[] fields = trimmed.split("\\s+");
                    // The last six fields are M, N, NZ, QN, QNZ and OPT.
                    if (fields.length >= 7) {
                        final String id = String.join("", Arrays.copyOf(fields, fields.length - 6));
                        if (key.equals(canonicalProblemKey(id))) {
                            final Double opt = tryParseDouble(fields[fields.length - 1]);
                            if (opt != null && Double.isFinite(opt)) {
                                return opt;
                            }
                            throw new IOException("Invalid reference objective for " + name);
                        }
                    }
                }
            }
        }
        throw new IOException("Missing reference objective for " + name);
    }

    private Double tryParseDouble(final String value) {
        try {
            return parseDouble(value);
        } catch (NumberFormatException ex) {
            return null;
        }
    }

    private Path resolveMetadataPath(final Path directory) {
        final List<Path> candidates = Arrays.asList(
                directory.resolve("00readme.qp"),
                directory.resolve("00README.QP"),
                directory.getParent() == null ? null : directory.getParent().resolve("00readme.qp"),
                directory.getParent() == null ? null : directory.getParent().resolve("00README.QP")
        );

        for (Path candidate : candidates) {
            if (candidate != null && Files.isRegularFile(candidate)) {
                return candidate;
            }
        }
        return null;
    }

    private String canonicalProblemKey(final String value) {
        final StringBuilder builder = new StringBuilder(value.length());
        for (int i = 0; i < value.length(); i++) {
            final char c = Character.toLowerCase(value.charAt(i));
            if (Character.isLetterOrDigit(c)) {
                builder.append(c);
            }
        }
        return builder.toString();
    }

    private String parseSectionHeader(final String rawLine,
                                      final String trimmed) {
        if (rawLine.isEmpty() || Character.isWhitespace(rawLine.charAt(0))) {
            return null;
        }
        final String upper = trimmed.toUpperCase(Locale.ROOT);
        final String[] tokens = upper.split("\\s+");
        if (tokens.length == 0) {
            return null;
        }
        final String head = tokens[0];
        if ("OBJECT".equals(head) && tokens.length > 1 && "BOUND".equals(tokens[1])) {
            return "OBJECT BOUND";
        }
        if ("NAME".equals(head) ||
            "OBJSENSE".equals(head) ||
            "OBJNAME".equals(head) ||
            "ROWS".equals(head) ||
            "COLUMNS".equals(head) ||
            "RHS".equals(head) ||
            "RANGES".equals(head) ||
            "BOUNDS".equals(head) ||
            "QUADOBJ".equals(head) ||
            "QMATRIX".equals(head) ||
            "DMATRIX".equals(head) ||
            "ENDATA".equals(head)) {
            return head;
        }
        return null;
    }

    private double parseDouble(final String value) {
        return Double.parseDouble(value.replace('D', 'E').replace('d', 'e'));
    }

    /**
     * Parse one MPS/QPS data line using whitespace tokenization.
     *
     * <p>For Maros-Meszaros files this avoids silent truncation of long names
     * (for example variable names beyond index 999/1000) that can happen with
     * strict fixed-width slicing.</p>
     *
     * @param line raw data line (original line, not trimmed)
     * @return parsed tokens
     */
    private String[] parseDataTokens(final String line) {
        final String trimmed = line.trim();
        if (trimmed.isEmpty()) {
            return new String[0];
        }
        return trimmed.split("\\s+");
    }

    /**
     * Parse one MPS/QPS data line using either whitespace tokenization or fixed
     * MPS columns.
     *
     * <p>Most Maros-Meszaros files use free whitespace-separated names, including
     * names longer than eight characters. Some older fixed-format files, however,
     * use the full eight-character MPS name fields and embed spaces inside names
     * (for example {@code "DEDO3 1R"}). Whitespace tokenization would split such
     * names and silently merge rows/columns. This method keeps the free parser by
     * default, but switches to fixed columns when the free tokens cannot form
     * valid row/value pairs for the current section.</p>
     *
     * @param line raw data line
     * @param section active MPS/QPS section
     * @return parsed tokens
     */
    private String[] parseDataTokens(final String line, final String section) {
        final String[] freeTokens = parseDataTokens(line);
        if (shouldUseFixedFormat(line, section, freeTokens)) {
            return parseFixedDataTokens(line, section);
        }
        return freeTokens;
    }

    private String[] parseDataTokens(final String line,
                                     final String section,
                                     final boolean fixedFormat) {
        if (fixedFormat && isFixedFormatSection(section)) {
            return parseFixedDataTokens(line, section);
        }
        return parseDataTokens(line, section);
    }

    private boolean isFixedFormatSection(final String section) {
        return "ROWS".equals(section) ||
               "COLUMNS".equals(section) ||
               "RHS".equals(section) ||
               "RANGES".equals(section) ||
               "BOUNDS".equals(section) ||
               "QUADOBJ".equals(section) ||
               "QMATRIX".equals(section) ||
               "DMATRIX".equals(section);
    }

    private boolean shouldUseFixedFormat(final String line,
                                         final String section,
                                         final String[] freeTokens) {
        if (line.isEmpty() || !Character.isWhitespace(line.charAt(0)) || section == null) {
            return false;
        }

        if ("ROWS".equals(section)) {
            final String[] fixedTokens = parseFixedDataTokens(line, section);
            return fixedTokens.length == 2 && freeTokens.length != 2;
        }

        if ("BOUNDS".equals(section)) {
            final String[] fixedTokens = parseFixedDataTokens(line, section);
            return fixedTokens.length >= 3 &&
                   fixedTokens[2].indexOf(' ') >= 0 &&
                   (freeTokens.length > 4 || (fixedTokens.length > 3 && freeTokens.length > 3 &&
                    tryParseDouble(freeTokens[3]) == null));
        }

        if ("COLUMNS".equals(section) || "RHS".equals(section) || "RANGES".equals(section) ||
            "QUADOBJ".equals(section) || "QMATRIX".equals(section) || "DMATRIX".equals(section)) {
            final String[] fixedTokens = parseFixedDataTokens(line, section);
            if (fixedTokens.length < 3 || tryParseDouble(fixedTokens[2]) == null) {
                return false;
            }
            if (freeTokens.length < 3 || tryParseDouble(freeTokens[2]) == null) {
                return true;
            }
            return fixedTokens.length >= 5 && tryParseDouble(fixedTokens[4]) != null &&
                   (freeTokens.length < 5 || tryParseDouble(freeTokens[4]) == null);
        }

        return false;
    }

    private String[] parseFixedDataTokens(final String line, final String section) {
        final List<String> tokens = new ArrayList<>();

        if ("ROWS".equals(section)) {
            addFixedField(tokens, line, 1, 3);
            addFixedField(tokens, line, 4, 12);
        } else if ("BOUNDS".equals(section)) {
            addFixedField(tokens, line, 1, 3);
            addFixedField(tokens, line, 4, 12);
            addFixedField(tokens, line, 14, 22);
            addFixedField(tokens, line, 24, 36);
        } else {
            addFixedField(tokens, line, 4, 12);
            addFixedField(tokens, line, 14, 22);
            addFixedField(tokens, line, 24, 36);
            addFixedField(tokens, line, 39, 47);
            addFixedField(tokens, line, 49, 61);
        }

        return tokens.toArray(new String[0]);
    }

    private void addFixedField(final List<String> tokens,
                               final String line,
                               final int start,
                               final int end) {
        if (line.length() <= start) {
            return;
        }
        final String token = line.substring(start, Math.min(line.length(), end)).trim();
        if (!token.isEmpty()) {
            tokens.add(token);
        }
    }

    private static final class ProblemLayout {
        private final Map<String, Character> rows = new LinkedHashMap<>();
        private final Map<String, Integer> varIndex = new LinkedHashMap<>();
        private final Map<String, Integer> constraintRowIndex = new LinkedHashMap<>();
        private String objectiveRow;
        private int constraintRowCount;
        private boolean fixedFormat;
        private boolean upper;
        private boolean lower;

        private void addVariable(final String name) {
            if (!varIndex.containsKey(name)) {
                varIndex.put(name, varIndex.size());
            }
        }
    }
}
