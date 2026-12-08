import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Standalone Java Application Module: PGCB Dispatch Association Rule Miner.
 *
 * Implements the Exp 5 Execution Contract:
 *   java AprioriModule --input <csv_path> --params <json_string>
 *
 * Pure JDK 21 implementation (no external JSON/CSV dependencies) supporting
 * domain and quantile numeric discretization, level-wise Apriori frequent
 * itemset mining, and Support/Confidence/Lift rule ranking.
 */
public class AprioriModule {

    private static final List<String> REQUIRED_COLS = Arrays.asList(
        "season", "time_period", "demand_mw", "gas_ratio", "coal_ratio", "load_shedding_class"
    );

    private static class RecordRow {
        final String season;
        final String timePeriod;
        final double demandMw;
        final double gasRatio;
        final double coalRatio;
        final String loadSheddingClass;

        RecordRow(String season, String timePeriod, double demandMw, double gasRatio,
                  double coalRatio, String loadSheddingClass) {
            this.season = season;
            this.timePeriod = timePeriod;
            this.demandMw = demandMw;
            this.gasRatio = gasRatio;
            this.coalRatio = coalRatio;
            this.loadSheddingClass = loadSheddingClass;
        }
    }

    private static class Rule {
        final List<String> lhs;
        final List<String> rhs;
        final double support;
        final double confidence;
        final double lift;
        final int count;

        Rule(List<String> lhs, List<String> rhs, double support, double confidence, double lift, int count) {
            this.lhs = lhs;
            this.rhs = rhs;
            this.support = support;
            this.confidence = confidence;
            this.lift = lift;
            this.count = count;
        }

        String lhsString() {
            return String.join(", ", lhs);
        }

        String rhsString() {
            return String.join(", ", rhs);
        }
    }

    public static void main(String[] args) {
        Locale.setDefault(Locale.US);
        try {
            String inputPath = null;
            String paramsJson = "{}";
            for (int i = 0; i < args.length; i++) {
                if ("--input".equals(args[i]) && i + 1 < args.length) {
                    inputPath = args[++i];
                } else if ("--params".equals(args[i]) && i + 1 < args.length) {
                    paramsJson = args[++i];
                }
            }
            if (inputPath == null || inputPath.isBlank()) {
                throw new IllegalArgumentException("Missing required argument: --input <csv_path>");
            }

            Map<String, String> rawParams = parseFlatJsonObject(paramsJson);
            double minSupport = clampDouble(parseDoubleOrDefault(rawParams.get("min_support"), 0.15), 0.05, 0.60);
            double minConfidence = clampDouble(parseDoubleOrDefault(rawParams.get("min_confidence"), 0.70), 0.30, 0.99);
            String binning = rawParams.getOrDefault("binning", "domain");
            if (!"domain".equals(binning) && !"quantile".equals(binning)) {
                throw new IllegalArgumentException("Unsupported binning mode: " + binning);
            }
            String targetFilter = rawParams.getOrDefault("target_filter", "load_shedding_only");
            if (!"all".equals(targetFilter) && !"load_shedding_only".equals(targetFilter)
                && !"load_shedding_yes".equals(targetFilter)) {
                throw new IllegalArgumentException("Unsupported target_filter: " + targetFilter);
            }
            int maxRules = clampInt(parseIntOrDefault(rawParams.get("max_rules"), 20), 5, 50);

            List<RecordRow> records = loadCsv(inputPath);
            String output = runApriori(inputPath, records, minSupport, minConfidence, binning, targetFilter, maxRules);
            System.out.println(output);
        } catch (Exception ex) {
            String errJson = "{"
                + "\"module_id\":\"java_apriori\","
                + "\"language\":\"Java\","
                + "\"method\":\"Association Rules\","
                + "\"status\":\"error\","
                + "\"error\":\"" + escapeJson(ex.getMessage() != null ? ex.getMessage() : ex.toString()) + "\""
                + "}";
            System.out.println(errJson);
            System.err.println("[java_apriori] Error: " + ex.getMessage());
            System.exit(1);
        }
    }

    private static List<RecordRow> loadCsv(String path) throws IOException {
        List<RecordRow> rows = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new FileInputStream(path), StandardCharsets.UTF_8))) {
            String headerLine = br.readLine();
            if (headerLine == null) {
                throw new IllegalArgumentException("CSV file is empty: " + path);
            }
            List<String> headers = splitCsvLine(headerLine);
            Map<String, Integer> colIdx = new HashMap<>();
            for (int i = 0; i < headers.size(); i++) {
                colIdx.put(headers.get(i).trim(), i);
            }
            for (String req : REQUIRED_COLS) {
                if (!colIdx.containsKey(req)) {
                    throw new IllegalArgumentException("Dataset missing required column: " + req);
                }
            }

            String line;
            int lineNum = 1;
            while ((line = br.readLine()) != null) {
                lineNum++;
                if (line.trim().isEmpty()) {
                    continue;
                }
                List<String> fields = splitCsvLine(line);
                if (fields.size() < headers.size()) {
                    throw new IllegalArgumentException("Malformed CSV row at line " + lineNum);
                }
                String season = fields.get(colIdx.get("season")).trim();
                String timePeriod = fields.get(colIdx.get("time_period")).trim();
                double demandMw = Double.parseDouble(fields.get(colIdx.get("demand_mw")).trim());
                double gasRatio = Double.parseDouble(fields.get(colIdx.get("gas_ratio")).trim());
                double coalRatio = Double.parseDouble(fields.get(colIdx.get("coal_ratio")).trim());
                String lsClass = fields.get(colIdx.get("load_shedding_class")).trim();
                rows.add(new RecordRow(season, timePeriod, demandMw, gasRatio, coalRatio, lsClass));
            }
        }
        if (rows.isEmpty()) {
            throw new IllegalArgumentException("Dataset contains zero data rows");
        }
        return rows;
    }

    private static List<String> splitCsvLine(String line) {
        List<String> out = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char ch = line.charAt(i);
            if (ch == '"') {
                inQuotes = !inQuotes;
            } else if (ch == ',' && !inQuotes) {
                out.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(ch);
            }
        }
        out.add(cur.toString());
        return out;
    }

    private static String runApriori(
            String inputPath,
            List<RecordRow> records,
            double minSupport,
            double minConfidence,
            String binning,
            String targetFilter,
            int maxRules) {

        int n = records.size();
        double[] demandCuts = new double[]{7500.0, 11000.0};
        double[] gasCuts = new double[]{50.0, 65.0};
        double[] coalCuts = new double[]{5.0, 20.0};

        if ("quantile".equals(binning)) {
            demandCuts = tertiles(records.stream().mapToDouble(r -> r.demandMw).sorted().toArray());
            gasCuts = tertiles(records.stream().mapToDouble(r -> r.gasRatio).sorted().toArray());
            coalCuts = tertiles(records.stream().mapToDouble(r -> r.coalRatio).sorted().toArray());
        }

        List<Set<String>> transactions = new ArrayList<>(n);
        for (RecordRow r : records) {
            Set<String> tx = new TreeSet<>();
            tx.add("season=" + r.season);
            tx.add("time_period=" + r.timePeriod);
            tx.add(binLabel("demand", r.demandMw, demandCuts, "MW", binning, "Low", "Medium", "High"));
            tx.add(binLabel("gas_ratio", r.gasRatio, gasCuts, "%", binning, "Low", "Medium", "High"));
            tx.add(binLabel("coal_ratio", r.coalRatio, coalCuts, "%", binning,
                    "domain".equals(binning) ? "Minimal" : "Low",
                    "domain".equals(binning) ? "Moderate" : "Medium",
                    "High"));
            tx.add("load_shedding=" + r.loadSheddingClass);
            transactions.add(tx);
        }

        int minSupCount = Math.max(1, (int) Math.ceil(minSupport * n - 1e-9));

        // Frequent 1-itemsets
        Map<String, Integer> itemCounts = new HashMap<>();
        for (Set<String> tx : transactions) {
            for (String item : tx) {
                itemCounts.merge(item, 1, Integer::sum);
            }
        }

        Map<List<String>, Integer> allFrequent = new LinkedHashMap<>();
        List<List<String>> currentLevel = new ArrayList<>();
        List<String> sortedItems = new ArrayList<>(itemCounts.keySet());
        Collections.sort(sortedItems);
        for (String item : sortedItems) {
            int cnt = itemCounts.get(item);
            if (cnt >= minSupCount) {
                List<String> singleton = Collections.singletonList(item);
                currentLevel.add(singleton);
                allFrequent.put(singleton, cnt);
            }
        }

        List<Integer> levelCounts = new ArrayList<>();
        if (!currentLevel.isEmpty()) {
            levelCounts.add(currentLevel.size());
        }

        // Level-wise Apriori loop (k >= 2)
        int k = 2;
        while (!currentLevel.isEmpty() && k <= 6) {
            List<List<String>> candidates = generateCandidates(currentLevel, allFrequent);
            if (candidates.isEmpty()) {
                break;
            }
            Map<List<String>, Integer> candCounts = new HashMap<>();
            for (List<String> cand : candidates) {
                candCounts.put(cand, 0);
            }
            for (Set<String> tx : transactions) {
                for (List<String> cand : candidates) {
                    if (tx.containsAll(cand)) {
                        candCounts.put(cand, candCounts.get(cand) + 1);
                    }
                }
            }
            List<List<String>> nextLevel = new ArrayList<>();
            for (List<String> cand : candidates) {
                int cnt = candCounts.get(cand);
                if (cnt >= minSupCount) {
                    nextLevel.add(cand);
                    allFrequent.put(cand, cnt);
                }
            }
            if (!nextLevel.isEmpty()) {
                levelCounts.add(nextLevel.size());
            }
            currentLevel = nextLevel;
            k++;
        }

        // Association rule generation from frequent itemsets (size >= 2)
        List<Rule> allValidRules = new ArrayList<>();
        for (Map.Entry<List<String>, Integer> entry : allFrequent.entrySet()) {
            List<String> itemset = entry.getKey();
            int m = itemset.size();
            if (m < 2) {
                continue;
            }
            int itemsetCount = entry.getValue();
            double support = (double) itemsetCount / n;

            int maxMask = (1 << m) - 1;
            for (int mask = 1; mask < maxMask; mask++) {
                List<String> lhs = new ArrayList<>();
                List<String> rhs = new ArrayList<>();
                for (int b = 0; b < m; b++) {
                    if ((mask & (1 << b)) != 0) {
                        lhs.add(itemset.get(b));
                    } else {
                        rhs.add(itemset.get(b));
                    }
                }
                Integer lhsCount = allFrequent.get(lhs);
                Integer rhsCount = allFrequent.get(rhs);
                if (lhsCount == null || rhsCount == null || lhsCount == 0 || rhsCount == 0) {
                    continue;
                }
                double confidence = (double) itemsetCount / lhsCount;
                if (confidence + 1e-9 < minConfidence) {
                    continue;
                }
                double rhsSupport = (double) rhsCount / n;
                double lift = confidence / rhsSupport;
                allValidRules.add(new Rule(lhs, rhs, support, confidence, lift, itemsetCount));
            }
        }

        // Apply target_filter after computing exact support/confidence/lift
        List<Rule> filtered = new ArrayList<>();
        for (Rule r : allValidRules) {
            if ("all".equals(targetFilter)) {
                filtered.add(r);
            } else if ("load_shedding_only".equals(targetFilter)) {
                if (r.rhs.size() == 1 && r.rhs.get(0).startsWith("load_shedding=")) {
                    filtered.add(r);
                }
            } else if ("load_shedding_yes".equals(targetFilter)) {
                if (r.rhs.size() == 1 && "load_shedding=Yes".equals(r.rhs.get(0))) {
                    filtered.add(r);
                }
            }
        }

        filtered.sort(Comparator
            .comparingDouble((Rule r) -> -r.lift)
            .thenComparingDouble(r -> -r.confidence)
            .thenComparingDouble(r -> -r.support)
            .thenComparing(Rule::lhsString));

        int totalMatching = filtered.size();
        List<Rule> returned = filtered.size() > maxRules ? filtered.subList(0, maxRules) : filtered;

        double topLift = returned.isEmpty() ? 0.0 : returned.get(0).lift;
        double topConf = returned.stream().mapToDouble(r -> r.confidence).max().orElse(0.0);

        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"module_id\": \"java_apriori\",\n");
        sb.append("  \"language\": \"Java\",\n");
        sb.append("  \"method\": \"Association Rules\",\n");
        sb.append("  \"status\": \"ok\",\n");

        // Metrics KPI cards
        sb.append("  \"metrics\": [\n");
        sb.append(metricJson("Rules Returned", String.valueOf(returned.size()),
                "of " + totalMatching + " matching (" + allValidRules.size() + " total)", "accent")).append(",\n");
        sb.append(metricJson("Frequent Itemsets", String.valueOf(allFrequent.size()),
                "max itemset size k=" + levelCounts.size(), "neutral")).append(",\n");
        sb.append(metricJson("Top Lift",
                returned.isEmpty() ? "—" : String.format("%.2fx", topLift),
                "interestingness (> 1.0 positive)", "neutral")).append(",\n");
        sb.append(metricJson("Peak Confidence",
                returned.isEmpty() ? "—" : String.format("%.1f%%", topConf * 100.0),
                String.format("min_sup %.0f%% / min_conf %.0f%%", minSupport * 100.0, minConfidence * 100.0), "neutral")).append("\n");
        sb.append("  ],\n");

        // Artifacts
        sb.append("  \"artifacts\": [\n");

        // 1. Rules Table
        sb.append("    {\n");
        sb.append("      \"type\": \"table\",\n");
        sb.append("      \"title\": \"Discovered Association Rules (Ranked by Lift)\",\n");
        sb.append("      \"columns\": [\"Antecedent (LHS)\", \"Consequent (RHS)\", \"Support\", \"Confidence\", \"Lift\"],\n");
        sb.append("      \"right_align_cols\": [2, 3, 4],\n");
        sb.append("      \"rows\": [");
        for (int i = 0; i < returned.size(); i++) {
            Rule r = returned.get(i);
            if (i > 0) sb.append(",");
            sb.append("\n        [")
              .append("\"").append(escapeJson(r.lhsString())).append("\", ")
              .append("\"").append(escapeJson(r.rhsString())).append("\", ")
              .append("\"").append(String.format("%.1f%%", r.support * 100.0)).append("\", ")
              .append("\"").append(String.format("%.1f%%", r.confidence * 100.0)).append("\", ")
              .append("\"").append(String.format("%.2f", r.lift)).append("\"")
              .append("]");
        }
        sb.append(returned.isEmpty() ? "]\n" : "\n      ]\n");
        sb.append("    },\n");

        // 2. Bar chart of top rules by lift
        int chartCount = Math.min(6, returned.size());
        double maxLiftVal = 1.0;
        for (int i = 0; i < chartCount; i++) {
            maxLiftVal = Math.max(maxLiftVal, returned.get(i).lift);
        }
        sb.append("    {\n");
        sb.append("      \"type\": \"bar_chart\",\n");
        sb.append("      \"title\": \"Top Rules by Lift\",\n");
        sb.append("      \"subtitle\": \"Highest-lift dispatch patterns under current thresholds\",\n");
        sb.append("      \"bars\": [");
        for (int i = 0; i < chartCount; i++) {
            Rule r = returned.get(i);
            if (i > 0) sb.append(",");
            double pct = (r.lift / maxLiftVal) * 100.0;
            String lbl = r.lhsString() + " => " + r.rhsString();
            sb.append("\n        {")
              .append("\"label\": \"").append(escapeJson(lbl)).append("\", ")
              .append("\"value\": ").append(String.format("%.3f", r.lift)).append(", ")
              .append("\"display_value\": \"").append(String.format("Lift %.2f (%.0f%%)", r.lift, r.confidence * 100.0)).append("\", ")
              .append("\"pct\": ").append(String.format("%.1f", pct)).append(", ")
              .append("\"tone\": \"").append(i == 0 ? "accent" : "neutral").append("\"")
              .append("}");
        }
        sb.append(chartCount == 0 ? "]\n" : "\n      ]\n");
        sb.append("    },\n");

        // 3. Discretization & level summary code block
        StringBuilder info = new StringBuilder();
        info.append("Discretization Mode: ").append(binning).append("\n");
        info.append(String.format("  demand_mw  cuts : <= %.1f | (%.1f, %.1f] | > %.1f MW%n",
                demandCuts[0], demandCuts[0], demandCuts[1], demandCuts[1]));
        info.append(String.format("  gas_ratio  cuts : <= %.1f | (%.1f, %.1f] | > %.1f%%%n",
                gasCuts[0], gasCuts[0], gasCuts[1], gasCuts[1]));
        info.append(String.format("  coal_ratio cuts : <= %.1f | (%.1f, %.1f] | > %.1f%%%n",
                coalCuts[0], coalCuts[0], coalCuts[1], coalCuts[1]));
        info.append("\nApriori Frequent Itemset Levels (min_sup_count = ").append(minSupCount).append("/").append(n).append("):\n");
        for (int i = 0; i < levelCounts.size(); i++) {
            info.append("  L").append(i + 1).append(": ").append(levelCounts.get(i)).append(" frequent itemsets\n");
        }
        info.append("Total rules before filter: ").append(allValidRules.size())
            .append(" | After target_filter (").append(targetFilter).append("): ").append(totalMatching);

        sb.append("    {\n");
        sb.append("      \"type\": \"code_block\",\n");
        sb.append("      \"title\": \"PGCB Discretization & Apriori Lattice Summary\",\n");
        sb.append("      \"content\": \"").append(escapeJson(info.toString())).append("\"\n");
        sb.append("    }\n");
        sb.append("  ],\n");

        // Details
        String fileName = new java.io.File(inputPath).getName();
        sb.append("  \"details\": {\n");
        sb.append("    \"dataset\": \"").append(escapeJson(fileName)).append("\",\n");
        sb.append("    \"rows\": ").append(n).append(",\n");
        sb.append("    \"params\": {\n");
        sb.append("      \"min_support\": ").append(String.format("%.2f", minSupport)).append(",\n");
        sb.append("      \"min_confidence\": ").append(String.format("%.2f", minConfidence)).append(",\n");
        sb.append("      \"binning\": \"").append(escapeJson(binning)).append("\",\n");
        sb.append("      \"target_filter\": \"").append(escapeJson(targetFilter)).append("\",\n");
        sb.append("      \"max_rules\": ").append(maxRules).append("\n");
        sb.append("    }\n");
        sb.append("  }\n");
        sb.append("}\n");
        return sb.toString();
    }

    private static List<List<String>> generateCandidates(
            List<List<String>> prevLevel, Map<List<String>, Integer> prevFrequent) {
        List<List<String>> candidates = new ArrayList<>();
        int size = prevLevel.size();
        if (size == 0) {
            return candidates;
        }
        int kMinus1 = prevLevel.get(0).size();
        for (int i = 0; i < size; i++) {
            List<String> a = prevLevel.get(i);
            for (int j = i + 1; j < size; j++) {
                List<String> b = prevLevel.get(j);
                boolean prefixEqual = true;
                for (int p = 0; p < kMinus1 - 1; p++) {
                    if (!a.get(p).equals(b.get(p))) {
                        prefixEqual = false;
                        break;
                    }
                }
                if (!prefixEqual) {
                    break;
                }
                List<String> joined = new ArrayList<>(kMinus1 + 1);
                joined.addAll(a);
                joined.add(b.get(kMinus1 - 1));
                if (allSubsetsFrequent(joined, prevFrequent)) {
                    candidates.add(joined);
                }
            }
        }
        return candidates;
    }

    private static boolean allSubsetsFrequent(List<String> itemset, Map<List<String>, Integer> prevFrequent) {
        for (int skip = 0; skip < itemset.size(); skip++) {
            List<String> sub = new ArrayList<>(itemset.size() - 1);
            for (int idx = 0; idx < itemset.size(); idx++) {
                if (idx != skip) {
                    sub.add(itemset.get(idx));
                }
            }
            if (!prevFrequent.containsKey(sub)) {
                return false;
            }
        }
        return true;
    }

    private static double[] tertiles(double[] sorted) {
        int n = sorted.length;
        double q33 = sorted[Math.min(n - 1, n / 3)];
        double q66 = sorted[Math.min(n - 1, (2 * n) / 3)];
        return new double[]{q33, q66};
    }

    private static String binLabel(
            String attr, double val, double[] cuts, String unit, String binning,
            String lowName, String midName, String highName) {
        if ("domain".equals(binning)) {
            if (val < cuts[0]) {
                return String.format("%s=%s (<%.0f%s)", attr, lowName, cuts[0], "%".equals(unit) ? "%" : "");
            } else if (val <= cuts[1]) {
                return String.format("%s=%s (%.0f-%.0f%s)", attr, midName, cuts[0], cuts[1], "%".equals(unit) ? "%" : "");
            } else {
                return String.format("%s=%s (>%.0f%s)", attr, highName, cuts[1], "%".equals(unit) ? "%" : "");
            }
        }
        if (val <= cuts[0]) {
            return String.format("%s=%s (<=%.1f)", attr, lowName, cuts[0]);
        } else if (val <= cuts[1]) {
            return String.format("%s=%s (%.1f-%.1f)", attr, midName, cuts[0], cuts[1]);
        } else {
            return String.format("%s=%s (>%.1f)", attr, highName, cuts[1]);
        }
    }

    private static String metricJson(String label, String value, String sublabel, String tone) {
        return "    {\"label\":\"" + escapeJson(label) + "\","
             + "\"value\":\"" + escapeJson(value) + "\","
             + "\"sublabel\":\"" + escapeJson(sublabel) + "\","
             + "\"tone\":\"" + escapeJson(tone) + "\"}";
    }

    private static Map<String, String> parseFlatJsonObject(String json) {
        Map<String, String> map = new HashMap<>();
        if (json == null || json.isBlank()) {
            return map;
        }
        Pattern pair = Pattern.compile("\"([^\"]+)\"\\s*:\\s*(\"([^\"]*)\"|[-+]?[0-9]*\\.?[0-9]+|true|false|null)");
        Matcher m = pair.matcher(json);
        while (m.find()) {
            String key = m.group(1);
            String rawVal = m.group(3) != null ? m.group(3) : m.group(2);
            map.put(key, rawVal);
        }
        return map;
    }

    private static double parseDoubleOrDefault(String s, double fallback) {
        if (s == null) return fallback;
        try {
            return Double.parseDouble(s);
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private static int parseIntOrDefault(String s, int fallback) {
        if (s == null) return fallback;
        try {
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private static double clampDouble(double v, double lo, double hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static int clampInt(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static String escapeJson(String s) {
        if (s == null) return "";
        StringBuilder out = new StringBuilder(s.length() + 16);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '\\': out.append("\\\\"); break;
                case '"': out.append("\\\""); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
            }
        }
        return out.toString();
    }
}
