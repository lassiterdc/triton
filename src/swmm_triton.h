/** @file swmm_triton.h
 *  @brief Couples the TRITON surface solver to the SWMM sewer network, and makes
 *         a hotstart resume reproduce the full-window SWMM trajectory.
 *
 *  Maps each SWMM surface node onto the TRITON cell containing it, partitions the
 *  node set across the owning MPI ranks, and exchanges a weir/orifice flux each
 *  step. SWMM holds routing state and accumulators no TRITON checkpoint records,
 *  so a resume rebuilds them from a per-checkpoint state snapshot, with the
 *  per-step exchange side-file replay (exact, cost growing with t_k) as fallback.
 *
 *  @author Mario Morales Hernandez
 *  @author J. Fernández-Pato
 *  @author Daniel Lassiter
 *  @author Sudershan Gangrade
 *  @author Shih-Chieh Kao
 *  @bug No known bugs.
 */



#ifndef SWMM_TRITON_H
#define SWMM_TRITON_H

#ifdef TRITON_SWMM

// SWMM internal headers (must be included before swmm5.h for TRUE/FALSE macros)
#include "consts.h"
#include "datetime.h"
#include "enums.h"
#include "error.h"
#include "objects.h"
#include "funcs.h"
#include "macros.h"
#include "text.h"

// SWMM API header
#include "swmm5.h"

// Defined in the vendored routing.c and declared here, beside their only caller
// (init_swmm), rather than in funcs.h. routing_nodeHasFlowInflow reports whether
// node j's external inflows include a FLOW inflow; it is read only when no
// coupling node is declared (the coupled list is then the FLOW-inflow set) and by
// the startup disclosure line. routing_setCouplingNodes builds the slot map that
// gives each coupling node its exchange slot, and returns a SWMM error code.
extern "C" int routing_nodeHasFlowInflow(int j);
extern "C" int routing_setCouplingNodes(const int* nodeIndex, int n);

#include <algorithm>
#include <fstream>
#include <sstream>
#include <cstring>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <cfloat>
#include <memory>
#include <filesystem>

#include "constants.h"
#include "string_utils.h"
#include "mpi_utils.h"
#include "diag_log.h"
#include <sys/stat.h>
#include <dirent.h>

namespace SWMM_triton
{

	// Exchange-replay side-file header (V2): {int32 magic, int32 num_nodes, int32 value_width}.
	// V1 stored only magic+num_nodes -- both precision-independent -- so a side-file written
	// by a build of the other value_t replayed every record with a wrong stride, silently.
	// V2 records the stored width and refuses a disagreement; a V1 file fails the magic
	// check (never read as a width) and must be re-created from a clean start.
	static constexpr int32_t EXCHANGE_LOG_MAGIC = 0x53574D4D;        // ASCII "SWMM": V1, kept for the legacy diagnostic
	static constexpr int32_t EXCHANGE_LOG_MAGIC_V2 = 0x53574D32;     // ASCII "SWM2"
	static constexpr int32_t EXCHANGE_LOG_MAGIC_V3 = 0x53574D33;     // ASCII "SWM3": V2 plus an int32 coupling_flags word
	static constexpr int32_t EXCHANGE_LOG_FLAG_SUBSTEP = 1;          // coupling_flags bit 0: cfg swmm_substep=1
	static constexpr int32_t EXCHANGE_LOG_VALUE_WIDTH = static_cast<int32_t>(sizeof(value_t));
	static constexpr std::size_t EXCHANGE_LOG_HEADER_BYTES = 3 * sizeof(int32_t);
	static constexpr std::size_t EXCHANGE_LOG_HEADER_BYTES_V3 = 4 * sizeof(int32_t);

	// Single expression of the V2 layout: the writer and the reader below share it, so
	// the two sides cannot drift and a test can exercise the layout without a solver run.

	/** @brief Writes the side-file header: magic, node count, stored value_t width. With
	 *  coupling_flags 0 it is the V2 header byte for byte; a nonzero word writes V3, which
	 *  appends the word (bit 0 = sub-stepping, cfg swmm_substep=1). */
	static inline void write_exchange_log_header(std::ostream& out, int32_t num_nodes, int32_t coupling_flags = 0)
	{
		const int32_t magic = coupling_flags != 0 ? EXCHANGE_LOG_MAGIC_V3 : EXCHANGE_LOG_MAGIC_V2;
		const int32_t n     = num_nodes;
		const int32_t width = EXCHANGE_LOG_VALUE_WIDTH;
		out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
		out.write(reinterpret_cast<const char*>(&n),     sizeof(n));
		out.write(reinterpret_cast<const char*>(&width), sizeof(width));
		if (coupling_flags != 0)
			out.write(reinterpret_cast<const char*>(&coupling_flags), sizeof(coupling_flags));
	}

	/** @brief The header fields, as read off disk (V2 has no flags word and reads as flags 0). */
	struct exchange_log_header_t
	{
		int32_t magic       = 0;
		int32_t num_nodes   = 0;
		int32_t value_width = 0;
		int32_t coupling_flags = 0;    ///< V3 only: bit 0 = sub-stepping
		bool    complete    = false;   ///< false when the file ended mid-header; fields read in full are kept

		/// Bytes the header occupies on disk, i.e. the offset of the first record.
		std::size_t header_bytes() const
		{
			return magic == EXCHANGE_LOG_MAGIC_V3 ? EXCHANGE_LOG_HEADER_BYTES_V3 : EXCHANGE_LOG_HEADER_BYTES;
		}
	};

	/** @brief Why a side-file header was refused. One value per diagnostic. */
	enum class exchange_header_status
	{
		ok = 0,
		bad_magic,             ///< not a readable V2 header (V1 legacy file, or short/absent header)
		node_count_mismatch,   ///< the .inp / coupling changed between runs
		value_width_mismatch,  ///< written by a build whose value_t differs from this one
		unknown_coupling_flags, ///< a V3 flags word sets a bit this build does not know
		coupling_flags_mismatch ///< the run's swmm_substep differs from the one the file was written under
	};

	/** @brief Reads the V2 header, leaving fields that cannot be read in full at 0 and
	 *  complete=false, so a truncated header is refused as bad_magic rather than as a
	 *  stream error. On a complete header the get pointer sits at the first record. */
	static inline exchange_log_header_t read_exchange_log_header(std::istream& in)
	{
		exchange_log_header_t h;
		const std::streamsize w = (std::streamsize)sizeof(int32_t);

		in.read(reinterpret_cast<char*>(&h.magic), sizeof(int32_t));
		if (in.gcount() != w) { h.magic = 0; return h; }
		in.read(reinterpret_cast<char*>(&h.num_nodes), sizeof(int32_t));
		if (in.gcount() != w) { h.num_nodes = 0; return h; }
		in.read(reinterpret_cast<char*>(&h.value_width), sizeof(int32_t));
		if (in.gcount() != w) { h.value_width = 0; return h; }
		if (h.magic == EXCHANGE_LOG_MAGIC_V3)
		{
			in.read(reinterpret_cast<char*>(&h.coupling_flags), sizeof(int32_t));
			if (in.gcount() != w) { h.coupling_flags = 0; return h; }
		}
		h.complete = true;
		return h;
	}

	/** @brief Validates a V2 header against the running build. Check order is
	 *  load-bearing: magic (with completeness) before the fields, so a V1 legacy
	 *  file is reported as a bad header and never as a wrong width; node count
	 *  before width, matching the on-disk field order. */
	static inline exchange_header_status
	validate_exchange_log_header(const exchange_log_header_t& h,
	                             int32_t expected_nodes,
	                             int32_t running_value_width,
	                             int32_t running_coupling_flags = 0)
	{
		if (!h.complete)                          return exchange_header_status::bad_magic;
		if (h.magic != EXCHANGE_LOG_MAGIC_V2 && h.magic != EXCHANGE_LOG_MAGIC_V3)
		                                          return exchange_header_status::bad_magic;
		if (h.num_nodes != expected_nodes)        return exchange_header_status::node_count_mismatch;
		if (h.value_width != running_value_width) return exchange_header_status::value_width_mismatch;
		if ((h.coupling_flags & ~EXCHANGE_LOG_FLAG_SUBSTEP) != 0)
		                                          return exchange_header_status::unknown_coupling_flags;
		if (h.coupling_flags != running_coupling_flags)
		                                          return exchange_header_status::coupling_flags_mismatch;
		return exchange_header_status::ok;
	}

	// --- The coupled-node list, read as SWMM reads the same input ------------------
	// TRITON and SWMM pair coupled nodes by POSITION, not by name: SWMM consumes the
	// exchange array and fills the depth array over its FLOW-inflow nodes in node
	// order, so a list that differs from SWMM's (a node missing or extra, or another
	// order) hands each surface cell another node's sewer flow with no error. These
	// helpers reproduce SWMM's section rule, tokenizer and FLOW test (input.c,
	// inflow.c), and init_swmm checks the result against the running engine.

	/** @brief Splits one .inp line into tokens exactly as SWMM's getTokens does.
	 *
	 *  Text from the first ';' onward is dropped, even inside quotes; tokens are
	 *  separated by space, tab, CR or LF; a token that opens with '"' runs to the next
	 *  '"' (or the end of the line) and excludes both quotes.
	 */
	static inline std::vector<std::string> swmm_inp_tokens(const std::string& line)
	{
		const std::string s = line.substr(0, line.find(';'));
		const char* sep = " \t\n\r";
		std::vector<std::string> toks;
		std::size_t i = 0;
		while (i < s.size()) {
			if (std::strchr(sep, s[i]) != nullptr) { ++i; continue; }
			const bool quoted = (s[i] == '"');
			const std::size_t start = quoted ? i + 1 : i;
			std::size_t end = quoted ? s.find_first_of("\"\n", start) : s.find_first_of(sep, start);
			if (end == std::string::npos) end = s.size();
			toks.push_back(s.substr(start, end - start));
			i = end + 1;
		}
		return toks;
	}

	/** @brief ASCII upper case, the folding SWMM applies when it compares names and
	 *  keywords (UCHAR in hash.c), so two spellings SWMM treats as one name compare
	 *  equal here too. */
	static inline std::string swmm_upper(std::string s)
	{
		for (char& c : s) if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
		return s;
	}

	/** @brief What the common read of an .inp file yields, and the coupled list. */
	struct inp_coupled_list_t
	{
		std::vector<std::string> names;              ///< coupled nodes, in SWMM node order
		std::vector<std::string> junction_names;     ///< [JUNCTIONS] data lines, file order
		std::vector<double>      junction_max_depth; ///< each junction's third token (0 if absent)
		std::vector<std::string> coord_names;        ///< [COORDINATES] data lines, file order
		std::vector<double>      coord_x;
		std::vector<double>      coord_y;
		/// [INFLOWS] data lines as (node, constituent) tokens, file order. Read in every
		/// branch, because reading is not selecting; only the legacy branch derives
		/// coupling nodes from them.
		std::vector<std::pair<std::string, std::string>> inflow_lines;
		std::vector<std::string> pollutants;         ///< [POLLUTANTS] names, upper case
	};

	/** @brief Reads [JUNCTIONS], [COORDINATES], [INFLOWS] and [POLLUTANTS] from an .inp.
	 *
	 *  A section starts at any line whose first token begins with '[' and runs to the
	 *  next such line, wherever the line is indented and whatever comment follows it,
	 *  and every occurrence of a section is read -- as SWMM reads its input. It selects
	 *  no coupling node: names is left empty for resolve_coupling_nodes to fill.
	 */
	static inline inp_coupled_list_t read_inp_sections(std::istream& in)
	{
		inp_coupled_list_t r;
		enum { OTHER, JUNCTIONS, COORDINATES, INFLOWS, POLLUTANTS } sect = OTHER;
		std::string line;
		while (std::getline(in, line)) {
			const std::vector<std::string> tok = swmm_inp_tokens(line);
			if (tok.empty()) continue;
			if (tok[0][0] == '[') {
				const std::string h = swmm_upper(tok[0]);
				// SWMM's section keywords (text.h), which SWMM matches as a case-insensitive
				// prefix of the header token (findmatch in input.c), so "[INFLOW]" opens [INFLOWS].
				if      (h.rfind("[JUNC", 0) == 0)       sect = JUNCTIONS;
				else if (h.rfind("[COORDINATE", 0) == 0) sect = COORDINATES;
				else if (h.rfind("[INFLOW", 0) == 0)     sect = INFLOWS;
				else if (h.rfind("[POLLUT", 0) == 0)     sect = POLLUTANTS;
				else                                       sect = OTHER;
				continue;
			}
			if (sect == JUNCTIONS && tok.size() >= 2) {
				r.junction_names.push_back(tok[0]);
				r.junction_max_depth.push_back(tok.size() >= 3 ? std::strtod(tok[2].c_str(), nullptr) : 0.0);
			}
			else if (sect == COORDINATES && tok.size() >= 3) {
				r.coord_names.push_back(tok[0]);
				r.coord_x.push_back(std::strtod(tok[1].c_str(), nullptr));
				r.coord_y.push_back(std::strtod(tok[2].c_str(), nullptr));
			}
			else if (sect == INFLOWS && tok.size() >= 2) {
				r.inflow_lines.emplace_back(tok[0], tok[1]);
			}
			else if (sect == POLLUTANTS) {
				r.pollutants.push_back(swmm_upper(tok[0]));
			}
		}
		return r;
	}

	/** @brief Orders node names by their position in [JUNCTIONS].
	 *
	 *  That is the order SWMM numbers junctions, so it is SWMM's node order for a
	 *  junction-only list. A name absent from [JUNCTIONS] keeps its relative place
	 *  after them, and init_swmm refuses it. Names compare case-insensitively, as
	 *  SWMM's own lookup does.
	 */
	static inline std::vector<std::string> order_by_junction_position(const std::vector<std::string>& names,
	                                                                  const std::vector<std::string>& junction_names)
	{
		std::vector<std::string> junction_upper;
		for (const auto& j : junction_names) junction_upper.push_back(swmm_upper(j));
		std::vector<std::pair<std::size_t, std::size_t>> key;  // (sort key, list position)
		for (std::size_t i = 0; i < names.size(); ++i) {
			const auto it = std::find(junction_upper.begin(), junction_upper.end(), swmm_upper(names[i]));
			const std::size_t k = (it != junction_upper.end())
			                          ? static_cast<std::size_t>(it - junction_upper.begin())
			                          : junction_upper.size() + i;
			key.emplace_back(k, i);
		}
		std::sort(key.begin(), key.end());
		std::vector<std::string> out;
		for (const auto& k : key) out.push_back(names[k.second]);
		return out;
	}

	/** @brief The legacy coupled list: the nodes SWMM gives a FLOW inflow.
	 *
	 *  A node qualifies when an [INFLOWS] line's second token is not a [POLLUTANTS]
	 *  name and begins, case-insensitively, with FLOW (SWMM's own test), at most once
	 *  per node, ordered by order_by_junction_position. Pollutants are collected
	 *  before any inflow line is classified, because [POLLUTANTS] may follow
	 *  [INFLOWS] in the file. Used ONLY when no coupling node is declared: under a
	 *  declaration no [INFLOWS] line may add, remove or reorder a coupling node.
	 */
	static inline std::vector<std::string> derive_flow_inflow_coupled_nodes(const inp_coupled_list_t& m)
	{
		std::vector<std::string> coupled, coupled_upper;
		for (const auto& fl : m.inflow_lines) {
			const std::string param = swmm_upper(fl.second);
			if (std::find(m.pollutants.begin(), m.pollutants.end(), param) != m.pollutants.end()) continue;
			if (param.rfind("FLOW", 0) != 0) continue;
			const std::string node = swmm_upper(fl.first);
			if (std::find(coupled_upper.begin(), coupled_upper.end(), node) != coupled_upper.end()) continue;
			coupled.push_back(fl.first);
			coupled_upper.push_back(node);
		}
		return order_by_junction_position(coupled, m.junction_names);
	}

	/** @brief How the coupling nodes are declared: the cfg key swmm_coupling_nodes. */
	enum coupling_kind_t
	{
		COUPLING_LEGACY,        ///< key absent or empty: derived from [INFLOWS] FLOW lines
		COUPLING_LIST,          ///< key is a path: a one-column file of node names
		COUPLING_ALL_JUNCTIONS  ///< key is exactly ALL_JUNCTIONS
	};

	/** @brief A coupling declaration as read from the cfg (and, for a list, its file). */
	struct coupling_declaration_t
	{
		coupling_kind_t          kind = COUPLING_LEGACY;
		std::string              path;   ///< the list file (COUPLING_LIST)
		std::vector<std::string> names;  ///< the list's names, file order (COUPLING_LIST)
		std::vector<int>         lines;  ///< each name's 1-based line in the list file
	};

	/** @brief The coupling nodes a declaration selects from a parsed model.
	 *
	 *  The three branches are exclusive: a list gives exactly its names, in
	 *  [JUNCTIONS] order; ALL_JUNCTIONS gives exactly the junctions, in file order;
	 *  only with no declaration are the nodes derived from the [INFLOWS] FLOW lines,
	 *  and that derivation is called from this else and from nowhere else.
	 */
	static inline std::vector<std::string> resolve_coupling_nodes(const coupling_declaration_t& d,
	                                                              const inp_coupled_list_t& m)
	{
		if (d.kind == COUPLING_LIST) {
			return order_by_junction_position(d.names, m.junction_names);
		}
		else if (d.kind == COUPLING_ALL_JUNCTIONS) {
			return m.junction_names;
		}
		else {
			return derive_flow_inflow_coupled_nodes(m);
		}
	}

	/** @brief Reads a coupling-node list file: one name per line.
	 *
	 *  Surrounding whitespace is stripped; blank lines and lines beginning with ';'
	 *  are skipped; there is no header. Each name's 1-based line number is kept so a
	 *  refusal can name the line.
	 */
	static inline void read_coupling_list(std::istream& in, std::vector<std::string>& names, std::vector<int>& lines)
	{
		std::string line;
		int n = 0;
		while (std::getline(in, line)) {
			++n;
			const std::size_t b = line.find_first_not_of(" \t\r");
			if (b == std::string::npos) continue;
			const std::size_t e = line.find_last_not_of(" \t\r");
			const std::string name = line.substr(b, e - b + 1);
			if (name[0] == ';') continue;
			names.push_back(name);
			lines.push_back(n);
		}
	}

	/** @brief The first pair of names equal after SWMM's case fold, or {-1, -1}. */
	static inline std::pair<int, int> find_repeated_name(const std::vector<std::string>& names)
	{
		for (std::size_t i = 0; i < names.size(); ++i)
			for (std::size_t j = 0; j < i; ++j)
				if (swmm_upper(names[i]) == swmm_upper(names[j]))
					return {static_cast<int>(j), static_cast<int>(i)};
		return {-1, -1};
	}

	/** @brief One refusal of the per-node manhole table (swmm_manhole_table).
	 *
	 *  `what` is empty when there is no refusal. `line` is the 1-based line of the
	 *  table the refusal is about, or 0 when it names no line (a coupling node with
	 *  no row). The caller prefixes the file name.
	 */
	struct manhole_table_error_t
	{
		int line = 0;
		std::string what;
	};

	/** @brief A whole token read as one double: strtod must consume every character. */
	static inline bool parse_manhole_number(const std::string& tok, double& v)
	{
		if (tok.empty()) return false;
		char* end = nullptr;
		v = std::strtod(tok.c_str(), &end);
		return end == tok.c_str() + tok.size();
	}

	/** @brief Reads a per-node manhole table: one coupling node per line.
	 *
	 *  A line is the node name, the diameter in metres and the loss coefficient,
	 *  whitespace separated. Surrounding whitespace is stripped; blank lines and
	 *  lines beginning with ';' are skipped; there is no header (the coupling list's
	 *  rules with two more tokens). Each row's 1-based line number is kept so a
	 *  refusal can name the line. Stops at the first refusal, which is returned: a
	 *  line that is not exactly a name and two numbers, a diameter that is not
	 *  finite or not above zero, or a loss coefficient that is not finite or is
	 *  negative. A row with only one of the two values is the first of these.
	 */
	static inline manhole_table_error_t read_manhole_table(std::istream& in, std::vector<std::string>& names, std::vector<value_t>& diameters, std::vector<value_t>& losses, std::vector<int>& lines)
	{
		manhole_table_error_t err;
		std::string line;
		int n = 0;
		while (std::getline(in, line)) {
			++n;
			const std::size_t b = line.find_first_not_of(" \t\r");
			if (b == std::string::npos) continue;
			const std::size_t e = line.find_last_not_of(" \t\r");
			const std::string text = line.substr(b, e - b + 1);
			if (text[0] == ';') continue;

			std::istringstream ss(text);
			std::vector<std::string> tok;
			std::string t;
			while (ss >> t) tok.push_back(t);
			double d = 0.0, l = 0.0;
			if (tok.size() != 3 || !parse_manhole_number(tok[1], d) || !parse_manhole_number(tok[2], l)) {
				err.line = n;
				err.what = "expected a node name, a diameter in metres and a loss coefficient, found '" + text + "'";
				return err;
			}
			if (!std::isfinite(d) || !(d > 0.0)) {
				err.line = n;
				err.what = "the diameter of " + tok[0] + " must be finite and above zero, found '" + tok[1] + "'";
				return err;
			}
			if (!std::isfinite(l) || l < 0.0) {
				err.line = n;
				err.what = "the loss coefficient of " + tok[0] + " must be finite and not negative, found '" + tok[2] + "'";
				return err;
			}
			names.push_back(tok[0]);
			diameters.push_back(static_cast<value_t>(d));
			losses.push_back(static_cast<value_t>(l));
			lines.push_back(n);
		}
		return err;
	}

	/** @brief The table's names against the coupling nodes: a name repeated after
	 *         SWMM's case fold, then a name that is no coupling node. */
	static inline manhole_table_error_t check_manhole_table_names(const std::vector<std::string>& names, const std::vector<int>& lines, const std::vector<std::string>& coupling_names)
	{
		manhole_table_error_t err;
		const std::pair<int, int> rep_pair = find_repeated_name(names);
		if (rep_pair.first >= 0) {
			err.line = lines[rep_pair.second];
			err.what = "node " + names[rep_pair.second] + " repeats " + names[rep_pair.first] + " on line "
			           + std::to_string(lines[rep_pair.first]) + " (SWMM compares node names case-insensitively)";
			return err;
		}
		for (std::size_t i = 0; i < names.size(); ++i) {
			bool found = false;
			for (std::size_t j = 0; j < coupling_names.size(); ++j)
				if (swmm_upper(names[i]) == swmm_upper(coupling_names[j])) { found = true; break; }
			if (!found) {
				err.line = lines[i];
				err.what = "node " + names[i] + " is not a coupling node";
				return err;
			}
		}
		return err;
	}

	/** @brief Gives each coupling node the two values of the row whose name equals
	 *         it after SWMM's case fold, in coupling order.
	 *
	 *  diameter and loss are indexed by the coupling node's global index, as the
	 *  constant fill loop's are. Returns the index of the first coupling node with
	 *  no row, or -1 when every node has one; a node with no row is left untouched.
	 */
	static inline int assign_manhole_table(const std::vector<std::string>& coupling_names, const std::vector<std::string>& names, const std::vector<value_t>& diameters, const std::vector<value_t>& losses, std::vector<value_t>& diameter, std::vector<value_t>& loss)
	{
		int first_missing = -1;
		for (std::size_t i = 0; i < coupling_names.size(); ++i) {
			bool found = false;
			for (std::size_t j = 0; j < names.size(); ++j) {
				if (swmm_upper(coupling_names[i]) == swmm_upper(names[j])) {
					diameter[i] = diameters[j];
					loss[i] = losses[j];
					found = true;
					break;
				}
			}
			if (!found && first_missing < 0) first_missing = static_cast<int>(i);
		}
		return first_missing;
	}

	/** @brief Reads the manhole table at `path` and fills diameter[] and loss[] from it.
	 *
	 *  Every rank reads the same file, so every refusal stops every rank with
	 *  exit(EXIT_FAILURE), naming the file and the line, and none waits in a
	 *  collective. The solver fills nothing: the table is 1:1 with the coupling
	 *  nodes or the run stops. Rank 0 warns how many table diameters exceed dx.
	 */
	static inline void load_manhole_table(const std::string& path, const std::vector<std::string>& coupling_names, const value_t dx, const int rank, std::vector<value_t>& diameter, std::vector<value_t>& loss)
	{
		std::ifstream in(path.c_str());
		if (!in.is_open()) {
			std::cerr << ERROR "Cannot read the manhole table " << path << " (swmm_manhole_table)." << std::endl;
			exit(EXIT_FAILURE);
		}
		std::vector<std::string> names;
		std::vector<value_t> diameters, losses;
		std::vector<int> lines;
		manhole_table_error_t err = read_manhole_table(in, names, diameters, losses, lines);
		if (err.what.empty()) err = check_manhole_table_names(names, lines, coupling_names);
		if (!err.what.empty()) {
			std::cerr << ERROR "Manhole table " << path << " line " << err.line << ": " << err.what << "." << std::endl;
			exit(EXIT_FAILURE);
		}
		const int missing = assign_manhole_table(coupling_names, names, diameters, losses, diameter, loss);
		if (missing >= 0) {
			std::cerr << ERROR "Manhole table " << path << " has no row for coupling node " << coupling_names[missing]
			          << ": every coupling node needs a row (swmm_manhole_table)." << std::endl;
			exit(EXIT_FAILURE);
		}
		int above = 0;
		value_t largest = 0;
		for (std::size_t j = 0; j < diameters.size(); ++j) {
			if (diameters[j] > dx) ++above;
			if (diameters[j] > largest) largest = diameters[j];
		}
		if (above > 0 && rank == 0) {
			std::cerr << WARN "Manhole table: " << above << " of " << diameters.size()
			          << " diameters are greater than grid resolution (largest " << largest
			          << " m). This may cause numerical instabilities" << std::endl;
		}
	}

	/** @brief The coupled list with no coupling declaration (the legacy branch).
	 *
	 *  read_inp_sections followed by resolve_coupling_nodes on an empty declaration:
	 *  the coupled list a cfg without swmm_coupling_nodes gets.
	 */
	static inline inp_coupled_list_t parse_inp_coupled_list(std::istream& in)
	{
		inp_coupled_list_t r = read_inp_sections(in);
		r.names = resolve_coupling_nodes(coupling_declaration_t(), r);
		return r;
	}

	/** @brief The outcome of check_coupled_list_against_swmm. */
	struct coupled_list_check_t
	{
		bool        ok = true;
		int         entry = -1;   ///< first failing list position, or -1 for the count check
		std::string reason;
	};

	/** @brief Checks TRITON's coupled list against SWMM's FLOW-inflow nodes.
	 *
	 *  Passes iff every entry's SWMM node index exceeds the previous entry's, every
	 *  entry is a node SWMM gives a FLOW inflow, and the list is as long as SWMM's
	 *  FLOW-inflow set. Together those make the list exactly SWMM's set in SWMM's
	 *  order, which is what the positional pairing requires. Returns the first
	 *  failure, entry checks before the count.
	 *
	 *  @param swmm_index              each entry's swmm_getIndex(swmm_NODE, name)
	 *  @param has_flow_inflow         each entry's routing_nodeHasFlowInflow
	 *  @param swmm_flow_inflow_count  routing_nodeHasFlowInflow summed over SWMM's nodes
	 */
	static inline coupled_list_check_t
	check_coupled_list_against_swmm(const std::vector<int>& swmm_index,
	                                const std::vector<int>& has_flow_inflow,
	                                int swmm_flow_inflow_count)
	{
		coupled_list_check_t r;
		const int n = static_cast<int>(swmm_index.size());
		for (int i = 0; i < n; ++i) {
			if (i > 0 && swmm_index[i] <= swmm_index[i - 1]) {
				r.ok = false; r.entry = i;
				r.reason = "out of order: its SWMM node index does not exceed the previous entry's";
				return r;
			}
			if (!has_flow_inflow[i]) {
				r.ok = false; r.entry = i;
				r.reason = "SWMM gives this node no FLOW inflow";
				return r;
			}
		}
		if (n != swmm_flow_inflow_count) {
			r.ok = false; r.entry = -1;
			r.reason = "TRITON couples " + std::to_string(n) + " nodes but SWMM gives "
			         + std::to_string(swmm_flow_inflow_count) + " nodes a FLOW inflow";
		}
		return r;
	}

	/** @brief A coupled node's rim from its parsed [JUNCTIONS] depth and SWMM's full depth.
	 *
	 *  SWMM's full depth wins, because it is the depth SWMM itself floods and surcharges
	 *  at. The parsed token is kept only where it equals SWMM's value to within a
	 *  relative 1e-12: SWMM returns an unraised depth through two unit conversions that
	 *  can move its last bit, so keeping the token there leaves a model with no
	 *  crown-raised coupled node byte-identical to a solver that kept the token.
	 */
	static inline double coupled_node_rim(double token, double swmm_full_depth)
	{
		return std::fabs(swmm_full_depth - token) <= 1e-12 * std::fabs(swmm_full_depth)
		           ? token : swmm_full_depth;
	}

	/** @brief True when SWMM's flow unit is a US one (CFS, GPM or MGD). SWMM ties its
	 *  length unit to its flow unit, so in a US-flow model every length the engine
	 *  returns (swmm_NODE_ELEV, swmm_NODE_MAXDEPTH) is in feet; TRITON works in metres. */
	static inline bool swmm_flow_units_are_us(int flow_units)
	{
		return flow_units >= swmm_CFS && flow_units <= swmm_MGD;
	}

	/** @brief A length the SWMM engine returned, in metres: a US model's feet times
	 *  0.3048, SWMM's own feet-to-metres factor (MperFT in consts.h; UCF(LENGTH) in
	 *  swmm5.c), so a US model's rims and inverts are bit for bit its SI twin's. */
	static inline double swmm_engine_length_m(double length, bool us)
	{
		return us ? length * 0.3048 : length;
	}

	/** @brief A coupled node's rim in metres. In an SI model this is coupled_node_rim;
	 *  in a US model the parsed [JUNCTIONS] token is in feet, so it is never kept. */
	static inline double coupled_node_rim_m(double token, double swmm_full_depth, bool us)
	{
		return us ? swmm_engine_length_m(swmm_full_depth, true) : coupled_node_rim(token, swmm_full_depth);
	}

	/** @brief Groups this rank's coupling nodes by the TRITON cell they sit in.
	 *
	 *  Several coupling nodes may share a cell, and the exchange kernel runs one
	 *  thread per cell so that no two threads write one cell. Cells are listed in
	 *  the order their first node appears in pos; each cell's nodes are listed in
	 *  pos order, which is slot order because process_swmm_node_locations appends
	 *  nodes by ascending global index. start[c]..start[c+1] indexes nodes.
	 *  Returns the number of cells.
	 */
	static inline int build_coupled_cell_index(const std::vector<int>& pos, std::vector<int>& start,
	                                           std::vector<int>& nodes)
	{
		std::vector<int> cells;
		for (int p : pos)
			if (std::find(cells.begin(), cells.end(), p) == cells.end()) cells.push_back(p);
		start.assign(1, 0);
		nodes.clear();
		for (int cell : cells) {
			for (int k = 0; k < static_cast<int>(pos.size()); ++k)
				if (pos[k] == cell) nodes.push_back(k);
			start.push_back(static_cast<int>(nodes.size()));
		}
		return static_cast<int>(cells.size());
	}

	/** @brief True for a SWMM report error line: optional whitespace, "ERROR ", a digit
	 *  (^\s*ERROR [0-9]+). A bare substring test would also echo a title, a WARNING
	 *  naming an object, or any other report line that merely contains ERROR. */
	static inline bool is_swmm_error_line(const std::string& line)
	{
		std::size_t i = 0;
		while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
		return line.compare(i, 6, "ERROR ") == 0 && i + 6 < line.size()
		       && std::isdigit(static_cast<unsigned char>(line[i + 6]));
	}

	/** @brief True when a SWMM error line is a per-line INPUT error, which SWMM ends with
	 *  "at line N of input file:" or "at line N of [SECTION] section:" and follows with
	 *  the rejected input line (report_writeInputErrorMsg). Only then is the next report
	 *  line part of the message. */
	static inline bool swmm_error_line_names_input_line(std::string line)
	{
		while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
		auto ends = [&](const char* s) {
			const std::size_t n = std::strlen(s);
			return line.size() >= n && line.compare(line.size() - n, n, s) == 0;
		};
		return ends("input file:") || ends("section:");
	}

	/** @brief Echoes a closed SWMM report's error lines to `out`: a header naming the
	 *  report, every line is_swmm_error_line accepts, and after a per-line input error the
	 *  rejected input line (skipped if blank). Prints one line instead when the report
	 *  cannot be read, so a missing echo is never silent. Returns the lines echoed. */
	static inline int echo_swmm_report_errors(const char* report_path, std::ostream& out)
	{
		std::ifstream rpt(report_path);
		if (!rpt.is_open()) {
			out << "         The SWMM report " << report_path << " could not be read, so its error lines are not shown." << std::endl;
			return 0;
		}
		out << "         SWMM's report (" << report_path << ") says:\n";
		int echoed = 0;
		bool want_input_line = false;
		std::string line;
		while (std::getline(rpt, line)) {
			if (!line.empty() && line.back() == '\r') line.pop_back();
			if (want_input_line) {
				want_input_line = false;
				if (line.find_first_not_of(" \t") != std::string::npos && !is_swmm_error_line(line)) {
					out << "         " << line << "\n";
					++echoed;
					continue;
				}
			}
			if (is_swmm_error_line(line)) {
				out << "         " << line << "\n";
				++echoed;
				want_input_line = swmm_error_line_names_input_line(line);
			}
		}
		out << std::flush;
		return echoed;
	}


	// ---------------------------------------------------------------------------
	// Coupling interval and lag (cfg swmm_coupling_interval, swmm_coupling_lag).
	//
	// By default SWMM is stepped once per TRITON step with that step's exchange.
	// These two keys let an experiment ask what a slower or lagged coupling would
	// do. With interval N, every TRITON step still applies its own exchange to the
	// surface, but the volume (exchange_q * dt) is summed per node and SWMM is stepped
	// once per N steps with the summed dt and the dt-weighted mean exchange_q; the
	// depths it returns are held for the next N steps. With lag 1 the depths SWMM
	// returns reach the surface one TRITON step later than they would.
	//
	// Every checkpoint must hold a complete coupled state, so the coupling block
	// forces a SWMM step at the TRITON step that ends a print interval (and at the
	// last step of the run): the accumulator is then empty and no lagged depth is
	// pending when the checkpoint is written, and a resume restarts with the same
	// zeroed state a clean run has at that instant.
	//
	// The struct below is the pure bookkeeping (no MPI, no SWMM call) so a unit test
	// can drive it; triton.h owns the collectives and the swmm_step call. Every rank
	// holds one and calls it with the same global dt sequence, so the answer to
	// "does SWMM step now" is the same on every rank, which the gather needs.
	// ---------------------------------------------------------------------------

	/// Refusal text for a cfg pair outside its legal range, or an empty string
	/// when both values are legal. Rank 0 prints it and the run aborts.
	static inline std::string coupling_interval_cfg_error(int interval, int lag)
	{
		if (interval < 1)
			return "swmm_coupling_interval must be an integer >= 1, got " + std::to_string(interval);
		if (lag != 0 && lag != 1)
			return "swmm_coupling_lag must be 0 or 1, got " + std::to_string(lag);
		return std::string();
	}

	/// Refusal text for a swmm_substep value other than 0 or 1, or an empty string.
	static inline std::string substep_cfg_error(int substep)
	{
		if (substep != 0 && substep != 1)
			return "swmm_substep must be 0 or 1, read " + std::to_string(substep);
		return std::string();
	}

	/// Refusal text for a swmm_node_area_mean value other than 0 or 1, or an empty string.
	static inline std::string node_area_mean_cfg_error(int v)
	{
		if (v != 0 && v != 1)
			return "swmm_node_area_mean must be 0 or 1, read " + std::to_string(v);
		return std::string();
	}

	/// Refusal text for swmm_exchange_end_of_step and the settings it cannot be used
	/// with (DR-7), or an empty string. v is 0 or 1; when 1 the run refuses a coupling
	/// interval above 1, a coupling lag, swmm_substep=1 and a start from a checkpoint.
	static inline std::string exchange_end_of_step_cfg_error(int v, int interval, int lag,
	                                                         int substep, int checkpoint_id)
	{
		if (v != 0 && v != 1)
			return "swmm_exchange_end_of_step must be 0 or 1, read " + std::to_string(v);
		if (v == 0) return std::string();
		if (interval > 1)
			return "swmm_exchange_end_of_step=1 cannot be used with swmm_coupling_interval=" +
			       std::to_string(interval) +
			       ": a coupling interval above 1 is refused with the end-of-step exchange key";
		if (lag != 0)
			return "swmm_exchange_end_of_step=1 cannot be used with swmm_coupling_lag=" +
			       std::to_string(lag) +
			       ": a coupling lag is refused with the end-of-step exchange key";
		if (substep != 0)
			return "swmm_exchange_end_of_step=1 cannot be used with swmm_substep=" +
			       std::to_string(substep) +
			       ": SWMM sub-steps are refused with the end-of-step exchange key";
		if (checkpoint_id > 0)
			return "swmm_exchange_end_of_step=1 cannot start from a checkpoint (checkpoint_id=" +
			       std::to_string(checkpoint_id) +
			       "): a restart would need the last level change, exchange and step length, "
			       "and the last A and S";
		return std::string();
	}

	// --- End-of-step exchange rule (DR-5). The one unknown of a cell is its depth h1
	//     at the end of the step; all junctions of the cell are solved together. Each
	//     junction's sewer level at the end of the step is y + R (q + P), with
	//     R = dt / (A + S dt / 2) (R = 1 / S for a full EXTRAN junction, A = 0) and P
	//     the other flow into the junction. These are the pure arithmetic pieces: the
	//     kernel (exchange_end_of_step_cell) composes them, and the unit test checks
	//     them against hand-worked values.

	template<typename T>
	KOKKOS_INLINE_FUNCTION T exchange_end_of_step_rise(T A, T S, T dt)
	{
		if (A > 0) return dt / (A + 0.5 * S * dt);
		if (S > 0) return 1 / S;
		return 0;
	}

	template<typename T>
	KOKKOS_INLINE_FUNCTION T exchange_end_of_step_other_inflow(T dy, T A, T dt0, T S, T q0)
	{
		if (A <= 0) return -q0;
		return dy * (A / dt0 - 0.5 * S) - q0;
	}

	template<typename T>
	KOKKOS_INLINE_FUNCTION T exchange_end_of_step_node(T h1, T h0, T y, T z, T R, T P,
	                                                   T loss, T diam)
	{
		if (!(R > 0)) return 0;
		if (y > z) {
			// Level above the rim: q = K sign(e) sqrt(|e|), e = h1 + z - y - R (q + P);
			// closed solution for q. With d = h1 + z - y - R P and x = |e|^(1/2),
			// x^2 + K R x = |d|.
			T K = loss * (PI_ * 0.25 * diam * diam) * sqrt(2.0 * _G_);
			T d = h1 + z - y - R * P;
			T ad = fabs(d);
			if (ad == 0) return 0;
			T b = K * R;
			T x = 2.0 * ad / (sqrt(b * b + 4.0 * ad) + b);
			return (d > 0) ? K * x : -K * x;
		}
		// Level at or below the rim: today's free fall from the depth at the start of
		// the step, cut to (h1 + z - y) / R - P at most and never negative.
		T w = 0;
		if (h0 > 0)
			w = (2.0 / 3.0) * loss * PI_ * diam * sqrt(2.0 * _G_ * h0) * h0;
		T cap = (h1 + z - y) / R - P;
		if (cap < 0) cap = 0;
		return (w < cap) ? w : cap;
	}

	/// Refusal text for a swmm_book_surface_flood value other than 0 or 1, or an empty string.
	static inline std::string book_surface_flood_cfg_error(int v)
	{
		if (v != 0 && v != 1)
			return "swmm_book_surface_flood must be 0 or 1, read " + std::to_string(v);
		return std::string();
	}

	/// Refusal text for a swmm_stock_ponding value other than 0 or 1, or an empty string.
	static inline std::string stock_ponding_cfg_error(int v)
	{
		if (v != 0 && v != 1)
			return "swmm_stock_ponding must be 0 or 1, read " + std::to_string(v);
		return std::string();
	}

	/// Refusal text for a test switch (swmm_test_*) value outside 0..max_value (max_value 1,
	/// or 2 for swmm_test_ponded_implicit), or an empty string.
	static inline std::string test_switch_cfg_error(const std::string& key, int v, int max_value = 1)
	{
		if (v < 0 || v > max_value)
			return key + (max_value == 1 ? " must be 0 or 1, read " : " must be 0, 1 or 2, read ") + std::to_string(v);
		return std::string();
	}

	/// Refusal text for swmm_node_volume_exact=1 with a setting it cannot be used with, or
	/// an empty string: stock ponding and the ponding test switches.
	static inline std::string node_volume_exact_cfg_error(int stock_ponding, int ponded_consistent,
	                                                      int store_drop_booked, int ponded_relaxed,
	                                                      int ponded_implicit)
	{
		const char* other = stock_ponding != 0 ? "swmm_stock_ponding"
			: ponded_consistent != 0 ? "swmm_test_ponded_state_consistent"
			: store_drop_booked != 0 ? "swmm_test_store_drop_booked"
			: ponded_relaxed != 0 ? "swmm_test_ponded_relaxed"
			: ponded_implicit != 0 ? "swmm_test_ponded_implicit" : nullptr;
		if (other)
			return std::string("swmm_node_volume_exact=1 cannot be used with ") + other;
		return std::string();
	}

	/// Refusal text for a combination of the two ponding switches, or an empty string: each
	/// acts only on a node with A_eff, so under swmm_test_ponded_state_consistent=1, and the
	/// two solve the same node in different ways.
	static inline std::string ponding_switch_cfg_error(int consistent, int relaxed, int implicit)
	{
		if ((relaxed != 0 || implicit != 0) && consistent != 1)
			return "swmm_test_ponded_relaxed and swmm_test_ponded_implicit need swmm_test_ponded_state_consistent=1";
		if (relaxed != 0 && implicit != 0)
			return "swmm_test_ponded_relaxed and swmm_test_ponded_implicit cannot both be on";
		return std::string();
	}

	/// Refusal text for the per-sub-step capture settings, or an empty string: swmm_diag_substeps
	/// must be 0 or 1, and 1 only with swmm_substep=1 (a run that never sub-steps has no
	/// sub-step to capture); a node list (swmm_diag_substep_nodes) needs the capture on.
	static inline std::string diag_substeps_cfg_error(int diag_substeps, int substep, bool nodes_listed)
	{
		if (diag_substeps != 0 && diag_substeps != 1)
			return "swmm_diag_substeps must be 0 or 1, read " + std::to_string(diag_substeps);
		if (diag_substeps == 1 && substep != 1)
			return "swmm_diag_substeps=1 needs swmm_substep=1: a run that does not sub-step has no sub-step to capture";
		if (diag_substeps == 0 && nodes_listed)
			return "swmm_diag_substep_nodes is set but swmm_diag_substeps is 0: the node list has nothing to capture";
		return std::string();
	}

	struct coupling_interval_t
	{
		int interval = 1;   ///< TRITON steps per SWMM step (cfg swmm_coupling_interval)
		int lag = 0;        ///< 1: SWMM's depths reach the surface one TRITON step later

		// Carried between TRITON steps. Empty at every checkpoint (carries_state()).
		int steps = 0;                   ///< TRITON steps accumulated since SWMM last stepped
		double acc_dt = 0.0;             ///< sum of those steps' dt
		std::vector<double> acc_qdt;     ///< per local node: sum of exchange_q * dt
		std::vector<value_t> last_q;     ///< the most recent step's exchange_q, per local node
		std::vector<value_t> mean_q;     ///< scratch: the interval-mean exchange_q handed to SWMM
		std::vector<value_t> staged;     ///< scratch: the depths the scatter delivered this step
		std::vector<value_t> pending;    ///< lag 1: the previous SWMM step's depths, not yet applied
		bool has_pending = false;

		/// True when either key departs from its default. False selects the
		/// unchanged one-SWMM-step-per-TRITON-step block of triton.h.
		bool active() const { return interval != 1 || lag != 0; }

		/// Takes the two cfg values after coupling_interval_cfg_error accepted them.
		void configure(int interval_, int lag_) { interval = interval_; lag = lag_; }

		/// Sizes the per-node buffers to this rank's local coupled-node count; a
		/// rank with none keeps empty buffers and still counts steps and dt.
		void ensure_size(int n)
		{
			if ((int)acc_qdt.size() == n) return;
			acc_qdt.assign(n, 0.0);
			last_q.assign(n, (value_t)0.0);
			mean_q.assign(n, (value_t)0.0);
			staged.assign(n, (value_t)0.0);
			pending.assign(n, (value_t)0.0);
		}

		/// Adds one TRITON step: this rank's n exchange_q values and the step's dt.
		void accumulate(const value_t* q, int n, value_t dt)
		{
			ensure_size(n);
			for (int i = 0; i < n; ++i)
			{
				acc_qdt[i] += (double)q[i] * (double)dt;
				last_q[i] = q[i];
			}
			acc_dt += (double)dt;
			++steps;
		}

		/// SWMM steps when N TRITON steps have accumulated, or when `drain` forces it.
		bool step_due(bool drain) const { return drain || steps >= interval; }

		/// The dt handed to swmm_step and written to the side-file, in the width of
		/// the side-file's record so the replay passes SWMM the same number.
		value_t interval_dt() const { return (value_t)acc_dt; }

		/// The exchange_q handed to swmm_step: sum(q*dt)/sum(dt) per node. A
		/// one-step interval passes that step's q unchanged, because (q*dt)/dt is
		/// not always q in floating point and the one-step case should equal the
		/// default coupling exactly.
		value_t* interval_mean(int n)
		{
			ensure_size(n);
			if (steps == 1 || acc_dt <= 0.0) return last_q.data();
			for (int i = 0; i < n; ++i) mean_q[i] = (value_t)(acc_qdt[i] / acc_dt);
			return mean_q.data();
		}

		/// Forgets the accumulated interval, after SWMM has stepped on it.
		void clear_interval()
		{
			std::fill(acc_qdt.begin(), acc_qdt.end(), 0.0);
			acc_dt = 0.0;
			steps = 0;
		}

		/// The buffer the depth scatter writes into on a SWMM-stepping step.
		value_t* staged_depths(int n) { ensure_size(n); return staged.data(); }

		/// Applies the step's depth outcome to `held` (the per-rank new_depth the next
		/// exchange reads). stepped is false on a step where SWMM did not step: held
		/// depths stay (lag 0), or the pending depths are promoted (lag 1).
		/// Lag 0: a stepped result lands at once. Lag 1: a stepped result waits one
		/// more TRITON step, and a drain applies the freshest result at once and drops
		/// the wait, so every checkpoint holds the newest depths.
		void settle(value_t* held, int n, bool stepped, bool drain)
		{
			ensure_size(n);
			if (lag == 0)
			{
				if (stepped) std::copy(staged.begin(), staged.begin() + n, held);
				return;
			}
			if (stepped && drain)
			{
				std::copy(staged.begin(), staged.begin() + n, held);
				has_pending = false;
				return;
			}
			if (has_pending)
			{
				std::copy(pending.begin(), pending.begin() + n, held);
				has_pending = false;
			}
			if (stepped)
			{
				std::copy(staged.begin(), staged.begin() + n, pending.begin());
				has_pending = true;
			}
		}

		/// True when something this struct holds would be lost at a resume: steps
		/// accumulated and not yet given to SWMM, or lagged depths not yet applied.
		bool carries_state() const { return steps != 0 || has_pending; }
	};


	// ---------------------------------------------------------------------------
	// T1 capture encoders (cfg swmm_diag_steps, swmm_diag_node_path3_per_step,
	// swmm_diag_links). Each function below turns values already read from the SWMM
	// getters into the bytes of one record; none calls SWMM, MPI or touches a file, so
	// test_step_diag_log.cpp checks every layout in a plain process. The writer in
	// swmm_triton (capture_step_diag) only reads getter outputs after swmm_step and
	// hands them to these functions, so no capture can change a hydraulic value.
	// Layouts are those of the shape's section 2 table and erratum E-2: every record
	// starts with an f64 stamp (the END time of what it covers), which is what
	// diag_log's positioners read when they truncate a resumed file.
	// ---------------------------------------------------------------------------

	/// swmm_step_diag.bin: the fixed part of a record is 48 bytes,
	/// {f64 simtime, f64 dt, i32 trials, i32 n_nonconv, f64 p3_pos, f64 p3_neg,
	/// f64 link_volume}, and n_nonconv i32 ordinals follow it. The count sits at byte
	/// 20, so the positioner is counted_block_record_reader(48, 20, 4).
	static constexpr std::size_t STEP_DIAG_FIXED_BYTES = 48;
	static constexpr std::size_t STEP_DIAG_COUNT_OFFSET = 20;
	static constexpr std::size_t STEP_DIAG_ITEM_BYTES = sizeof(int32_t);

	/// swmm_step_diag.bin under swmm_substep=1 (magic DSP2): the 48-byte DSP1 fixed
	/// part, then {i32 n_substeps, i32 n_nonconv_substeps, f64 swmm_clock_s}, so the
	/// fixed part is 64 bytes; the count of ordinals still sits at byte 20.
	static constexpr std::size_t STEP_DIAG_V2_FIXED_BYTES = 64;

	/// Appends `bytes` raw bytes of `p` to `buf`.
	static inline void step_diag_put(std::vector<char>& buf, const void* p, std::size_t bytes)
	{
		const char* c = static_cast<const char*>(p);
		buf.insert(buf.end(), c, c + bytes);
	}

	/// One swmm_step_diag.bin record. `ordinals` holds n_nonconv non-outfall ordinals
	/// (the position among non-outfall nodes in SWMM node-index order, erratum E-10).
	static inline std::vector<char> encode_step_diag_record(double simtime, double dt, int32_t trials,
	                                                        int32_t n_nonconv, double p3_pos, double p3_neg,
	                                                        double link_volume, const int32_t* ordinals)
	{
		std::vector<char> b;
		b.reserve(STEP_DIAG_FIXED_BYTES + (std::size_t)(n_nonconv > 0 ? n_nonconv : 0) * STEP_DIAG_ITEM_BYTES);
		step_diag_put(b, &simtime, 8);
		step_diag_put(b, &dt, 8);
		step_diag_put(b, &trials, 4);
		step_diag_put(b, &n_nonconv, 4);
		step_diag_put(b, &p3_pos, 8);
		step_diag_put(b, &p3_neg, 8);
		step_diag_put(b, &link_volume, 8);
		if (n_nonconv > 0) step_diag_put(b, ordinals, (std::size_t)n_nonconv * STEP_DIAG_ITEM_BYTES);
		return b;
	}

	/// One DSP2 record: the DSP1 fixed part, the sub-step counts and SWMM's routing
	/// clock at the end of the step (sec), then the ordinals. trials, the non-converged
	/// ordinals and p3 sums describe the whole TRITON step (summed over its sub-steps).
	static inline std::vector<char> encode_step_diag_record_v2(double simtime, double dt, int32_t trials,
	                                                           int32_t n_nonconv, double p3_pos, double p3_neg,
	                                                           double link_volume, int32_t n_substeps,
	                                                           int32_t n_nonconv_substeps, double swmm_clock_s,
	                                                           const int32_t* ordinals)
	{
		std::vector<char> b;
		b.reserve(STEP_DIAG_V2_FIXED_BYTES + (std::size_t)(n_nonconv > 0 ? n_nonconv : 0) * STEP_DIAG_ITEM_BYTES);
		step_diag_put(b, &simtime, 8);
		step_diag_put(b, &dt, 8);
		step_diag_put(b, &trials, 4);
		step_diag_put(b, &n_nonconv, 4);
		step_diag_put(b, &p3_pos, 8);
		step_diag_put(b, &p3_neg, 8);
		step_diag_put(b, &link_volume, 8);
		step_diag_put(b, &n_substeps, 4);
		step_diag_put(b, &n_nonconv_substeps, 4);
		step_diag_put(b, &swmm_clock_s, 8);
		if (n_nonconv > 0) step_diag_put(b, ordinals, (std::size_t)n_nonconv * STEP_DIAG_ITEM_BYTES);
		return b;
	}

	/// swmm_node_path3_step.bin (T1c): {f64 simtime, f64 dt, f64[n]} per step.
	static inline std::size_t node_path3_step_record_bytes(int n) { return 16 + 8 * (std::size_t)n; }

	/// One swmm_node_path3_step.bin record: the step's END time, the dt SWMM was
	/// stepped with, and the signed path-3 volume (ft3) of each of the n non-outfall nodes.
	static inline std::vector<char> encode_node_path3_step_record(double simtime, double dt, const double* path3, int n)
	{
		std::vector<char> b;
		b.reserve(node_path3_step_record_bytes(n));
		step_diag_put(b, &simtime, 8);
		step_diag_put(b, &dt, 8);
		if (n > 0) step_diag_put(b, path3, 8 * (std::size_t)n);
		return b;
	}

	/// swmm_link_flow_diag.bin (T1d): {f64 simtime, f64[L] flow} per step.
	static inline std::size_t link_flow_record_bytes(int n_links) { return 8 + 8 * (std::size_t)n_links; }

	/// One swmm_link_flow_diag.bin record: the step's END time and the flow (cfs, link-direction
	/// sign) of each listed link, in the order of the swmm_link_flow_diag.links sidecar.
	static inline std::vector<char> encode_link_flow_record(double simtime, const double* flow, int n_links)
	{
		std::vector<char> b;
		b.reserve(link_flow_record_bytes(n_links));
		step_diag_put(b, &simtime, 8);
		if (n_links > 0) step_diag_put(b, flow, 8 * (std::size_t)n_links);
		return b;
	}

	/// swmm_substep_diag.bin (DSS1, cfg swmm_diag_substeps): one record per SWMM sub-step that
	/// ran the solve, {f64 clock_s, f64 h_s, i32 trials, i32 n_nonconv, f64 p3_pos, f64 p3_neg,
	/// i32 n_surcharged, i32 n_pond_clamped, f64 driven_link_vol_m3[n_driven]}. clock_s is SWMM's
	/// routing clock at the end of the sub-step (the stamp diag_log's positioner reads) and h_s
	/// its length. trials, the path-3 sums (ft3, over the non-outfall nodes) and the two node
	/// counts describe the sub-step's last trial. The volumes are what went through each driven
	/// outfall's one connected link over the sub-step, positive into the outfall (m3), in the
	/// order of outfall_stage.nodes; n_driven is the header's n_items.
	static inline std::size_t substep_diag_record_bytes(int n_driven) { return 48 + 8 * (std::size_t)n_driven; }

	/// One swmm_substep_diag.bin record.
	static inline std::vector<char> encode_substep_diag_record(double clock_s, double h_s, int32_t trials, int32_t n_nonconv,
	                                                           double p3_pos, double p3_neg, int32_t n_surcharged,
	                                                           int32_t n_pond_clamped, const double* driven_vol_m3,
	                                                           int n_driven)
	{
		std::vector<char> b;
		b.reserve(substep_diag_record_bytes(n_driven));
		step_diag_put(b, &clock_s, 8);
		step_diag_put(b, &h_s, 8);
		step_diag_put(b, &trials, 4);
		step_diag_put(b, &n_nonconv, 4);
		step_diag_put(b, &p3_pos, 8);
		step_diag_put(b, &p3_neg, 8);
		step_diag_put(b, &n_surcharged, 4);
		step_diag_put(b, &n_pond_clamped, 4);
		if (n_driven > 0) step_diag_put(b, driven_vol_m3, 8 * (std::size_t)n_driven);
		return b;
	}

	/// swmm_substep_node_p3.bin (DSN1, cfg swmm_diag_substep_nodes): per TRITON step that stepped
	/// SWMM, {f64 simtime, f64[3n] path3_ft3}: for each of the n listed nodes (the order of
	/// swmm_substep_node_p3.nodes) its path-3 volume summed over the step's sub-steps, split by
	/// the branch setNodeDepth last took in each sub-step: normal, surcharged, flooded.
	static inline std::size_t substep_node_p3_record_bytes(int n) { return 8 + 24 * (std::size_t)n; }

	/// One swmm_substep_node_p3.bin record.
	static inline std::vector<char> encode_substep_node_p3_record(double simtime, const double* path3_by_branch, int n)
	{
		std::vector<char> b;
		b.reserve(substep_node_p3_record_bytes(n));
		step_diag_put(b, &simtime, 8);
		if (n > 0) step_diag_put(b, path3_by_branch, 24 * (std::size_t)n);
		return b;
	}

	/// swmm_node_path3.bin (T1b): {f64 t_end, f64[n] pos, f64[n] neg, i32[n] n_nonconv}
	/// per print interval, n the non-outfall node count.
	static inline std::size_t node_path3_record_bytes(int n) { return 8 + 20 * (std::size_t)n; }

	/// The per-node interval sums of T1b. They live here, in the writer's own memory,
	/// and not in solver statics, so no value crosses a SWMM step boundary inside the
	/// solver. take() writes the interval's record and resets the sums, which is what
	/// the print-instant row does, so the sums are zero at every checkpoint and a
	/// resumed process starts them from zero as the clean run does.
	struct node_path3_interval_t
	{
		int                  n = 0;
		long                 steps = 0;      ///< SWMM steps added since the last take()
		std::vector<double>  pos;            ///< sum of the positive path-3 terms, per node
		std::vector<double>  neg;            ///< sum of the negative path-3 terms (<= 0), per node
		std::vector<int32_t> nonconv;        ///< steps the node ended non-converged

		/// Sizes the sums for n_nodes non-outfall nodes and zeroes them.
		void reset(int n_nodes)
		{
			n = n_nodes;
			steps = 0;
			pos.assign((std::size_t)n, 0.0);
			neg.assign((std::size_t)n, 0.0);
			nonconv.assign((std::size_t)n, 0);
		}

		/// Adds one SWMM step: path3[k] for every non-outfall ordinal k, and the n_nc
		/// ordinals of the nodes left non-converged. Returns false, adding nothing,
		/// when an ordinal is outside [0, n): the getter's contract makes that
		/// impossible, so the caller aborts rather than skewing a count.
		bool add_step(const double* path3, const int32_t* ordinals, int n_nc)
		{
			for (int j = 0; j < n_nc; ++j)
				if (ordinals[j] < 0 || ordinals[j] >= n) return false;
			for (int k = 0; k < n; ++k)
			{
				if (path3[k] > 0.0)      pos[(std::size_t)k] += path3[k];
				else if (path3[k] < 0.0) neg[(std::size_t)k] += path3[k];
			}
			for (int j = 0; j < n_nc; ++j) nonconv[(std::size_t)ordinals[j]] += 1;
			++steps;
			return true;
		}

		/// The record of the interval ending at t_end; the sums are reset.
		std::vector<char> take(double t_end)
		{
			std::vector<char> b;
			b.reserve(node_path3_record_bytes(n));
			step_diag_put(b, &t_end, 8);
			if (n > 0)
			{
				step_diag_put(b, pos.data(), 8 * (std::size_t)n);
				step_diag_put(b, neg.data(), 8 * (std::size_t)n);
				step_diag_put(b, nonconv.data(), 4 * (std::size_t)n);
			}
			reset(n);
			return b;
		}
	};

	/// swmm_node_volume.bin (DNV2, cfg swmm_diag_node_volume): one record per print interval,
	/// {f64 t_end, f64[n] dv, dvol, dlink, vin, vout, q_lost, d_drop, c_floor, gind_link,
	/// gind_lateral, gind_exchange (ft3), i32[n] n_normal, n_surcharged, n_flooded}, n the
	/// non-outfall node count in SWMM node-index order, 8 + 100n bytes. The eleven volume columns
	/// are sums over the interval's routing steps of the engine's per-step terms: the net inflow
	/// volume dV, the node volume change, the link-attributed storage (the step's depth change
	/// times the share of the node's surface area its attached links contributed), the gross
	/// inflow and outflow volumes, q_lost (the flooding outflow volume the engine books as
	/// system outflow), d_drop (store the non-flooded branch released), c_floor (volume the
	/// flooded branch created) and the positive component flows times dt: gind_link, gind_lateral
	/// and gind_exchange. R_node = dv - dvol - dlink - q_lost is the local closure the capture
	/// exists to grade. The three counts are the routing steps that took each branch of
	/// setNodeDepth. test/openloop/openloop_driver.c writes the same layout.
	/// With swmm_test_ponded_relaxed or swmm_test_ponded_implicit on, the file is DNV3: each
	/// record ends with f64[n] agreement_max (ft3), the largest |stored volume - A_eff x
	/// ponded depth| of an accepted routing step, and i32[n] steps_over, the accepted routing
	/// steps above 0.003 m3; a record is then 8 + 112n bytes.
	/// With swmm_node_volume_exact=1 the file is DNV4: each record ends with f64[n]
	/// carry_end (ft3), the water carried at the interval's end, and f64[n] carry_level_max
	/// (ft), the largest carried water of any routing step as a level (volume over the
	/// node's surface area); a record is then 8 + 116n bytes. Under it dvol holds the shaft
	/// water and dlink the change of the pipe water charged to the node, so dv - dvol -
	/// dlink is the change of the carried water.
	static inline std::size_t node_volume_record_bytes(int n) { return 8 + 100 * (std::size_t)n; }
	static constexpr int32_t MAGIC_SWMM_NODE_VOLUME_V4 = 0x444E5634; // "DNV4"

	/// The interval sums of swmm_node_volume.bin. As node_path3_interval_t: they live in the
	/// writer's own memory, so no value crosses a SWMM step boundary inside the solver, and
	/// take() writes the interval's record and resets the sums, so the sums are zero at every
	/// checkpoint and a resumed process starts them from zero as the clean run does.
	struct node_volume_interval_t
	{
		int                  n = 0;
		long                 steps = 0;      ///< SWMM steps added since the last take()
		std::vector<double>  dv;             ///< net inflow volume, per node
		std::vector<double>  dvol;           ///< node volume change, per node
		std::vector<double>  dlink;          ///< link-attributed storage, per node
		std::vector<double>  vin;            ///< gross inflow volume, per node
		std::vector<double>  vout;           ///< gross outflow volume, per node
		std::vector<double>  q_lost;         ///< flooding outflow volume booked as system outflow, per node
		std::vector<double>  d_drop;         ///< store released by the non-flooded branch, per node
		std::vector<double>  c_floor;        ///< volume created by the flooded branch, per node
		std::vector<double>  gind_link;      ///< link inflow plus link outflow volume, per node
		std::vector<double>  gind_lateral;   ///< |lateral inflow excluding the exchange| volume, per node
		std::vector<double>  gind_exchange;  ///< |exchange applied| volume, per node
		std::vector<int32_t> n_normal;       ///< steps the node took the normal branch
		std::vector<int32_t> n_surch;        ///< steps the node took the surcharge branch
		std::vector<int32_t> n_flood;        ///< steps the node flooded
		bool                 agreement = false; ///< DNV3: records carry the two agreement columns
		std::vector<double>  agree_max;      ///< largest store-law gap of an accepted step, per node
		std::vector<int32_t> agree_over;     ///< accepted steps above 0.003 m3, per node
		bool                 carried = false; ///< DNV4: records carry the two carried-water columns
		std::vector<double>  carry_end;       ///< water carried after the last step, per node (ft3)
		std::vector<double>  carry_level_max; ///< largest carried water of a step as a level, per node (ft)

		/// Sizes the sums for n_nodes non-outfall nodes and zeroes them.
		void reset(int n_nodes)
		{
			n = n_nodes;
			steps = 0;
			std::size_t m = (std::size_t)(n > 0 ? n : 0);
			dv.assign(m, 0.0);
			dvol.assign(m, 0.0);
			dlink.assign(m, 0.0);
			vin.assign(m, 0.0);
			vout.assign(m, 0.0);
			q_lost.assign(m, 0.0);
			d_drop.assign(m, 0.0);
			c_floor.assign(m, 0.0);
			gind_link.assign(m, 0.0);
			gind_lateral.assign(m, 0.0);
			gind_exchange.assign(m, 0.0);
			n_normal.assign(m, 0);
			n_surch.assign(m, 0);
			n_flood.assign(m, 0);
			agree_max.assign(m, 0.0);
			agree_over.assign(m, 0);
			carry_end.assign(m, 0.0);
			carry_level_max.assign(m, 0.0);
		}

		/// Adds the two carried-water values per non-outfall ordinal (node-major) of the step
		/// add_step took: the state after it, and its largest level.
		void add_carry(const double* carry)
		{
			for (std::size_t k = 0; k < (std::size_t)n; ++k)
			{
				carry_end[k] = carry[2 * k];
				carry_level_max[k] = std::max(carry_level_max[k], carry[2 * k + 1]);
			}
		}

		/// Adds one SWMM step: vol holds 5 values per non-outfall ordinal (dv, dvol, dlink,
		/// vin, vout, in that order), terms 6 (q_lost, d_drop, c_floor, gind_link,
		/// gind_lateral, gind_exchange) and branch 3 (normal, surcharged, flooded).
		void add_step(const double* vol, const double* terms, const int32_t* branch)
		{
			const std::size_t m = (std::size_t)n;
			for (std::size_t k = 0; k < m; ++k)
			{
				// swmm_getNodeVolumeStep and swmm_getNodeVolumeTerms write their values per
				// node, node-major (5*k + j, 6*k + j), as swmm5.h documents; they are gathered
				// into the record's column-major layout here, never read column-major off the
				// engine buffer.
				dv[k] += vol[5 * k];
				dvol[k] += vol[5 * k + 1];
				dlink[k] += vol[5 * k + 2];
				vin[k] += vol[5 * k + 3];
				vout[k] += vol[5 * k + 4];
				q_lost[k] += terms[6 * k];
				d_drop[k] += terms[6 * k + 1];
				c_floor[k] += terms[6 * k + 2];
				gind_link[k] += terms[6 * k + 3];
				gind_lateral[k] += terms[6 * k + 4];
				gind_exchange[k] += terms[6 * k + 5];
				n_normal[k] += branch[3 * k];
				n_surch[k] += branch[3 * k + 1];
				n_flood[k] += branch[3 * k + 2];
			}
			++steps;
		}

		/// Adds the two agreement values per non-outfall ordinal of the step add_step took.
		void add_agreement(const double* max_ft3, const int32_t* n_over)
		{
			for (std::size_t k = 0; k < (std::size_t)n; ++k)
			{
				agree_max[k] = std::max(agree_max[k], max_ft3[k]);
				agree_over[k] += n_over[k];
			}
		}

		/// The record of the interval ending at t_end; the sums are reset.
		std::vector<char> take(double t_end)
		{
			std::vector<char> b;
			b.reserve(node_volume_record_bytes(n) + (agreement ? 12 * (std::size_t)n : 0)
			          + (carried ? 16 * (std::size_t)n : 0));
			step_diag_put(b, &t_end, 8);
			if (n > 0)
			{
				step_diag_put(b, dv.data(), 8 * (std::size_t)n);
				step_diag_put(b, dvol.data(), 8 * (std::size_t)n);
				step_diag_put(b, dlink.data(), 8 * (std::size_t)n);
				step_diag_put(b, vin.data(), 8 * (std::size_t)n);
				step_diag_put(b, vout.data(), 8 * (std::size_t)n);
				step_diag_put(b, q_lost.data(), 8 * (std::size_t)n);
				step_diag_put(b, d_drop.data(), 8 * (std::size_t)n);
				step_diag_put(b, c_floor.data(), 8 * (std::size_t)n);
				step_diag_put(b, gind_link.data(), 8 * (std::size_t)n);
				step_diag_put(b, gind_lateral.data(), 8 * (std::size_t)n);
				step_diag_put(b, gind_exchange.data(), 8 * (std::size_t)n);
				step_diag_put(b, n_normal.data(), 4 * (std::size_t)n);
				step_diag_put(b, n_surch.data(), 4 * (std::size_t)n);
				step_diag_put(b, n_flood.data(), 4 * (std::size_t)n);
				if (agreement)
				{
					step_diag_put(b, agree_max.data(), 8 * (std::size_t)n);
					step_diag_put(b, agree_over.data(), 4 * (std::size_t)n);
				}
				if (carried)
				{
					step_diag_put(b, carry_end.data(), 8 * (std::size_t)n);
					step_diag_put(b, carry_level_max.data(), 8 * (std::size_t)n);
				}
			}
			reset(n);
			return b;
		}
	};

	/// swmm_conduit_attribution.bin (DCA1, cfg swmm_diag_conduit_attribution): one record per print
	/// interval for the m true conduits of swmm_conduit_attribution.links:
	/// {f64 t_end, i32 n_steps, i32 reserved, then nine f64[m] columns: v_start, v_end, h1_start,
	/// h1_end, h2_start, h2_end, attrib_end1, attrib_end2, abs_q_dt}, 16 + 72m bytes, ft3. v_* are
	/// snapshots of Link.newVolume and h*_* snapshots of each end's geometric half-volume at the
	/// interval's start and end; the start snapshot is the engine's state before the interval's first
	/// step and is written explicitly in every record. attrib_end* are sums over the routing steps of
	/// (depth change of the end node) x (surface area the conduit gave it) x barrels, abs_q_dt the
	/// sum of |newFlow| x dt, and n_steps the interval's routing-step count. The volume changes are
	/// differences of snapshots, derived in hhemt, never accumulated here.
	static inline std::size_t conduit_attribution_record_bytes(int m) { return 16 + 72 * (std::size_t)m; }

	/// swmm_conduit_momentum.bin (DCM1, cfg swmm_diag_conduit_momentum): one record per print
	/// interval for the m true conduits of swmm_conduit_momentum.links: {f64 t_end, i32
	/// n_steps, i32 reserved, then six f64[m] columns: full_time (s) with both ends full,
	/// head_diff_time (ft s) and flow_sq_time (cfs2 s), the integrals over that time of the
	/// head difference and of q|q|, q_start and q_end (cfs per barrel) at the interval's start
	/// and end, and max_miss (ft), the largest |head difference - friction - change of flow|
	/// of a routing step with both ends full}, 16 + 48m bytes. n_steps counts the SWMM steps
	/// of the interval that routed. test/openloop/openloop_driver.c writes the same layout.
	static constexpr int32_t MAGIC_SWMM_CONDUIT_MOMENTUM = 0x44434D31; // "DCM1"
	static inline std::size_t conduit_momentum_record_bytes(int m) { return 16 + 48 * (std::size_t)m; }

	/// The interval state of swmm_conduit_momentum.bin; take() writes and resets it.
	struct conduit_momentum_interval_t
	{
		int                 m = 0;
		int32_t             n_steps = 0;   ///< routing SWMM steps since the last take()
		std::vector<double> col;           ///< six columns of m, column-major

		void reset(int m_conduits)
		{
			m = m_conduits;
			n_steps = 0;
			col.assign(6 * (std::size_t)(m > 0 ? m : 0), 0.0);
		}

		/// Adds one SWMM step that routed: v holds 6 values per conduit, node-major.
		void add_step(const double* v)
		{
			const std::size_t c = (std::size_t)m;
			for (std::size_t k = 0; k < c; ++k)
			{
				for (std::size_t j = 0; j < 3; ++j) col[j * c + k] += v[6 * k + j];
				if (n_steps == 0) col[3 * c + k] = v[6 * k + 3];
				col[4 * c + k] = v[6 * k + 4];
				col[5 * c + k] = std::max(col[5 * c + k], v[6 * k + 5]);
			}
			++n_steps;
		}

		std::vector<char> take(double t_end)
		{
			std::vector<char> b;
			b.reserve(conduit_momentum_record_bytes(m));
			const int32_t reserved = 0;
			step_diag_put(b, &t_end, 8);
			step_diag_put(b, &n_steps, 4);
			step_diag_put(b, &reserved, 4);
			if (m > 0) step_diag_put(b, col.data(), 8 * col.size());
			reset(m);
			return b;
		}
	};

	/// The interval state of swmm_conduit_attribution.bin. The end snapshot of the last step is kept
	/// across take() as the next interval's start snapshot; the sums are zeroed by take().
	struct conduit_attribution_interval_t
	{
		int                  m = 0;
		long                 steps = 0;       ///< SWMM steps added since the last take()
		int32_t              n_steps = 0;     ///< routing steps added since the last take()
		bool                 have_prev = false; ///< prev_* hold the end snapshot of a step
		std::vector<double>  prev_v, prev_h1, prev_h2;     ///< the last step's end snapshot
		std::vector<double>  v_start, v_end, h1_start, h1_end, h2_start, h2_end;
		std::vector<double>  attrib1, attrib2, abs_q_dt;   ///< interval sums

		/// Sizes everything for m conduits and zeroes it, the snapshot included.
		void reset(int m_conduits)
		{
			m = m_conduits;
			have_prev = false;
			const std::size_t c = (std::size_t)(m > 0 ? m : 0);
			prev_v.assign(c, 0.0);
			prev_h1.assign(c, 0.0);
			prev_h2.assign(c, 0.0);
			v_start.assign(c, 0.0);
			v_end.assign(c, 0.0);
			h1_start.assign(c, 0.0);
			h1_end.assign(c, 0.0);
			h2_start.assign(c, 0.0);
			h2_end.assign(c, 0.0);
			clear_interval();
		}

		void clear_interval()
		{
			steps = 0;
			n_steps = 0;
			const std::size_t c = (std::size_t)(m > 0 ? m : 0);
			attrib1.assign(c, 0.0);
			attrib2.assign(c, 0.0);
			abs_q_dt.assign(c, 0.0);
		}

		/// Adds one SWMM step: snap holds 3 values per conduit of the state AFTER the step (v, h1,
		/// h2; null when the engine gave none, which leaves the snapshot as it was), att 3
		/// (attrib_end1, attrib_end2, abs_q_dt) and routing_steps its routing-step count.
		void add_step(const double* snap, const double* att, int routing_steps)
		{
			const std::size_t c = (std::size_t)m;
			if (steps == 0)
			{
				v_start = prev_v;
				h1_start = prev_h1;
				h2_start = prev_h2;
			}
			if (snap)
			{
				for (std::size_t k = 0; k < c; ++k)
				{
					prev_v[k] = snap[3 * k];
					prev_h1[k] = snap[3 * k + 1];
					prev_h2[k] = snap[3 * k + 2];
				}
				have_prev = true;
			}
			for (std::size_t k = 0; k < c; ++k)
			{
				attrib1[k] += att[3 * k];
				attrib2[k] += att[3 * k + 1];
				abs_q_dt[k] += att[3 * k + 2];
			}
			n_steps += routing_steps;
			++steps;
		}

		/// The record of the interval ending at t_end; the sums are cleared and the end snapshot
		/// becomes the next interval's start.
		std::vector<char> take(double t_end)
		{
			if (steps == 0)
			{
				v_start = prev_v;
				h1_start = prev_h1;
				h2_start = prev_h2;
			}
			v_end = prev_v;
			h1_end = prev_h1;
			h2_end = prev_h2;
			std::vector<char> b;
			b.reserve(conduit_attribution_record_bytes(m));
			const int32_t reserved = 0;
			step_diag_put(b, &t_end, 8);
			step_diag_put(b, &n_steps, 4);
			step_diag_put(b, &reserved, 4);
			if (m > 0)
			{
				const std::size_t bytes = 8 * (std::size_t)m;
				step_diag_put(b, v_start.data(), bytes);
				step_diag_put(b, v_end.data(), bytes);
				step_diag_put(b, h1_start.data(), bytes);
				step_diag_put(b, h1_end.data(), bytes);
				step_diag_put(b, h2_start.data(), bytes);
				step_diag_put(b, h2_end.data(), bytes);
				step_diag_put(b, attrib1.data(), bytes);
				step_diag_put(b, attrib2.data(), bytes);
				step_diag_put(b, abs_q_dt.data(), bytes);
			}
			clear_interval();
			return b;
		}
	};

	/// swmm_node_trace.bin (DNT1, cfg swmm_diag_node_trace): one record per SWMM routing step
	/// (per sub-step when sub-stepping) for the n nodes of the list file, in list order:
	/// {f64 t_end, f64 dt, i32 trials, i32 reserved, then per node {i32 branch, i32 flags,
	/// f64[18] dV, oldVolume, newVolume, yOld, yLast, yNew_before_clamps, yNew, surfArea_S,
	/// newSurfArea, ownArea, overflow, q_lost, q_link_in, q_link_out, q_lateral,
	/// q_exchange_applied, d_link_volume, head_increment}}, 24 + 152n bytes; volumes ft3, flows
	/// cfs, depths ft, areas ft2, the last trial's values. t_end is the engine's routing clock at the
	/// step's end in seconds. branch is 0 normal, 1 surcharged, 2 flooded; flags are bit0 canPond,
	/// bit1 isPonded, bit2 converged, bit3 clamp_ponded_drop, bit4 clamp_crown, bit5
	/// clamp_newly_ponded, bit6 clamp_zero, bit7 floor_created. The writer here and
	/// test/openloop/openloop_driver.c share this layout and the hhemt reader checks the file
	/// size against node_trace_record_bytes.
	static inline std::size_t node_trace_record_bytes(int n) { return 24 + 152 * (std::size_t)n; }

	/// One swmm_node_trace.bin record from one routing step of swmm_getNodeTrace's output:
	/// step points at {t_end, dt, trials, 0} then n x 20 doubles (branch, flags, 18 values).
	static inline std::vector<char> encode_node_trace_record(const double* step, int n)
	{
		std::vector<char> b;
		b.reserve(node_trace_record_bytes(n));
		const int32_t trials = (int32_t)step[2];
		const int32_t reserved = 0;
		step_diag_put(b, &step[0], 8);
		step_diag_put(b, &step[1], 8);
		step_diag_put(b, &trials, 4);
		step_diag_put(b, &reserved, 4);
		for (int k = 0; k < n; ++k)
		{
			const double* r = step + SWMM_NODE_TRACE_HEADER_VALUES + (std::size_t)k * SWMM_NODE_TRACE_NODE_VALUES;
			const int32_t branch = (int32_t)r[0];
			const int32_t flags = (int32_t)r[1];
			step_diag_put(b, &branch, 4);
			step_diag_put(b, &flags, 4);
			step_diag_put(b, r + 2, 8 * 18);
		}
		return b;
	}

	/// A sidecar: one name per line, UTF-8, no header (swmm_node_diag.nodes,
	/// swmm_link_flow_diag.links).
	static inline std::string format_name_list(const std::vector<std::string>& names)
	{
		std::string out;
		for (const std::string& s : names) { out += s; out += '\n'; }
		return out;
	}

	/// Units of the model's flow unit per cubic foot per second, for swmm_FlowUnitsProperty
	/// (cfs 1, gpm 448.831, mgd 0.64632, cms 0.0283168, lps 28.3168, mld 2.44657); 0 for a
	/// value outside the enum. swmm_getValue(swmm_LINK_FLOW) returns the model's flow unit,
	/// and swmm_link_flow_diag.bin is in cfs (erratum E-11).
	static inline double swmm_flow_units_per_cfs(int flow_units)
	{
		switch (flow_units)
		{
			case swmm_CFS: return 1.0;
			case swmm_GPM: return 448.831;
			case swmm_MGD: return 0.64632;
			case swmm_CMS: return 0.0283168;
			case swmm_LPS: return 28.3168;
			case swmm_MLD: return 2.44657;
			default:       return 0.0;
		}
	}

	/// A flow in the model's flow unit as cfs, the sign kept. `ok` is false (result 0) for
	/// an unknown unit.
	static inline double swmm_flow_to_cfs(double flow, int flow_units, bool& ok)
	{
		const double per_cfs = swmm_flow_units_per_cfs(flow_units);
		ok = per_cfs > 0.0;
		return ok ? flow / per_cfs : 0.0;
	}

	/// The links T1d writes. key "ALL" selects every link in SWMM link-index order;
	/// otherwise `listed` (the names of the file the key points at, file order) are
	/// matched to `all_links` case-insensitively, as SWMM's own lookup does, and the
	/// engine's spelling is returned. Returns an empty vector and sets `err` when a
	/// name is not a link of the model, a name repeats, or the list is empty. The
	/// returned names are in the order they are written, so the position of a name in
	/// all_links is its SWMM link index (`indices`, parallel to the result).
	static inline std::vector<std::string> select_diag_links(const std::string& key,
	                                                         const std::vector<std::string>& listed,
	                                                         const std::vector<std::string>& all_links,
	                                                         std::vector<int>& indices, std::string& err)
	{
		std::vector<std::string> out;
		indices.clear();
		err.clear();
		if (key == "ALL")
		{
			out = all_links;
			for (std::size_t i = 0; i < all_links.size(); ++i) indices.push_back((int)i);
			return out;
		}
		if (listed.empty()) { err = "the swmm_diag_links list names no link"; return out; }
		const std::pair<int, int> rep = find_repeated_name(listed);
		if (rep.first >= 0) { err = "swmm_diag_links names \"" + listed[rep.second] + "\" twice"; return std::vector<std::string>(); }
		for (const std::string& name : listed)
		{
			int found = -1;
			for (std::size_t i = 0; i < all_links.size(); ++i)
				if (swmm_upper(all_links[i]) == swmm_upper(name)) { found = (int)i; break; }
			if (found < 0) { err = "swmm_diag_links names \"" + name + "\", which is not a link of the SWMM model"; indices.clear(); return std::vector<std::string>(); }
			out.push_back(all_links[(std::size_t)found]);
			indices.push_back(found);
		}
		return out;
	}


	// ---------------------------------------------------------------------------
	// Driven-stage open-water outfalls (cfg swmm_driven_outfalls).
	//
	// A SWMM OUTFALL (type FIXED) named in the list stays an outfall: it is not a
	// coupling node, has no exchange slot, and neither exchange kernel sees it.
	// Before every SWMM step TRITON writes its fixed stage through the engine's own
	// setter (swmm_setValue(swmm_NODE_HEAD), which sets Outfall.fixedStage and
	// nothing else), the water-surface elevation of the cell that holds it, or the
	// outfall's invert when that cell is drier than hextra. After the step TRITON
	// reads the one connected link's flow: discharge to the open water leaves the
	// domain and touches no cell, backflow is taken from the cell by the one-node
	// manhole kernel's own rule (driven_outfall_backflow_cell below).
	//
	// Everything in this block is pure: no MPI, no engine call, no file. The class
	// below owns the collectives, the engine calls and the capture file, and the
	// unit tests (test_driven_outfall.cpp) drive these functions in a plain process.
	// With the key absent none of it runs.
	// ---------------------------------------------------------------------------

	/// outfall_stage.bin magic: ASCII "DOS1", most-significant byte first as the other
	/// capture magics of diag_log.h.
	static constexpr int32_t MAGIC_OUTFALL_STAGE = 0x444F5331;
	static const char* const OUTFALL_STAGE_NAME = "outfall_stage.bin";
	static const char* const OUTFALL_STAGE_NODES_NAME = "outfall_stage.nodes";

	/// One refusal of the driven-outfall list. `what` is empty when there is none; `line`
	/// is the 1-based list-file line the refusal is about, or 0 when it names no line.
	struct driven_outfall_error_t
	{
		int line = 0;
		std::string what;
	};

	/// The [OUTFALLS] data lines of an .inp as (name, TYPE upper case), file order, with
	/// SWMM's section rule and tokenizer (the third token of a line is the outfall type).
	static inline void read_inp_outfall_types(std::istream& in, std::vector<std::string>& names, std::vector<std::string>& types)
	{
		bool in_section = false;
		std::string line;
		while (std::getline(in, line)) {
			const std::vector<std::string> tok = swmm_inp_tokens(line);
			if (tok.empty()) continue;
			if (!tok[0].empty() && tok[0][0] == '[') {
				in_section = swmm_upper(tok[0]).rfind("[OUTFALL", 0) == 0;
				continue;
			}
			if (in_section && tok.size() >= 3) {
				names.push_back(tok[0]);
				types.push_back(swmm_upper(tok[2]));
			}
		}
	}

	/// A conduit's end nodes as the .inp states them: SWMM reverses a conduit whose slope
	/// is negative under dynamic wave routing and swaps its two end nodes, but the flow
	/// the engine API returns keeps the .inp orientation, so the sign of a driven
	/// outfall's link flow is decided from these names and not from the engine's ends.
	struct inp_conduit_ends_t
	{
		std::vector<std::string> names, from, to;
	};

	/// The [CONDUITS] data lines of an .inp: name, from node, to node (file order).
	static inline inp_conduit_ends_t read_inp_conduit_ends(std::istream& in)
	{
		inp_conduit_ends_t r;
		bool in_section = false;
		std::string line;
		while (std::getline(in, line)) {
			const std::vector<std::string> tok = swmm_inp_tokens(line);
			if (tok.empty()) continue;
			if (!tok[0].empty() && tok[0][0] == '[') {
				in_section = swmm_upper(tok[0]).rfind("[CONDUIT", 0) == 0;
				continue;
			}
			if (in_section && tok.size() >= 3) {
				r.names.push_back(tok[0]);
				r.from.push_back(tok[1]);
				r.to.push_back(tok[2]);
			}
		}
		return r;
	}

	/// +1 when a positive flow the engine API returns for the link runs INTO the node
	/// `outfall`, -1 when it runs out of it, 0 when the link is a conduit that the .inp
	/// does not join to the outfall. `link_name` is the engine's name of the link.
	static inline int driven_outfall_link_sign(const inp_conduit_ends_t& ends, const std::string& link_name,
	                                           const std::string& outfall)
	{
		for (std::size_t i = 0; i < ends.names.size(); ++i) {
			if (swmm_upper(ends.names[i]) != swmm_upper(link_name)) continue;
			if (swmm_upper(ends.to[i]) == swmm_upper(outfall))   return 1;
			if (swmm_upper(ends.from[i]) == swmm_upper(outfall)) return -1;
			return 0;
		}
		return 2;   // not a conduit of the .inp: the caller takes the engine's own ends
	}

	/// The driven-outfall list against what every rank can read from the .inp: a name
	/// repeated after SWMM's case fold; then, in list order, a name that is no OUTFALL
	/// node of the model; an outfall whose type is not FIXED; a node that is also a
	/// coupling node; a node with no [COORDINATES] entry. Returns the first refusal.
	/// The refusals that need the engine (the node's existence, its link count) are
	/// made in init_swmm on rank 0.
	static inline driven_outfall_error_t
	check_driven_outfalls(const std::vector<std::string>& names, const std::vector<int>& lines,
	                      const std::vector<std::string>& outfall_names, const std::vector<std::string>& outfall_types,
	                      const std::vector<std::string>& coupling_names, const std::vector<std::string>& coord_names)
	{
		driven_outfall_error_t err;
		const std::pair<int, int> rep = find_repeated_name(names);
		if (rep.first >= 0) {
			err.line = lines[rep.second];
			err.what = "node " + names[rep.second] + " repeats " + names[rep.first] + " on line "
			           + std::to_string(lines[rep.first]) + " (SWMM compares node names case-insensitively)";
			return err;
		}
		for (std::size_t i = 0; i < names.size(); ++i) {
			const std::string up = swmm_upper(names[i]);
			int found = -1;
			for (std::size_t j = 0; j < outfall_names.size(); ++j)
				if (swmm_upper(outfall_names[j]) == up) { found = static_cast<int>(j); break; }
			if (found < 0) {
				err.line = lines[i];
				err.what = "node " + names[i] + " is not an OUTFALL node of the SWMM model";
				return err;
			}
			if (outfall_types[found] != "FIXED") {
				err.line = lines[i];
				err.what = "node " + names[i] + " is a SWMM OUTFALL of type " + outfall_types[found]
				           + "; swmm_driven_outfalls lists outfalls of type FIXED only";
				return err;
			}
			for (const std::string& c : coupling_names)
				if (swmm_upper(c) == up) {
					err.line = lines[i];
					err.what = "node " + names[i] + " is also a coupling node; a driven outfall is never one";
					return err;
				}
			bool has_coord = false;
			for (const std::string& c : coord_names)
				if (swmm_upper(c) == up) { has_coord = true; break; }
			if (!has_coord) {
				err.line = lines[i];
				err.what = "node " + names[i] + " has no [COORDINATES] entry";
				return err;
			}
		}
		return err;
	}

	/// The rank whose strip holds global interior row `row` of the row-striped
	/// decomposition (`interior_rows[r]` is rank r's interior row count, the partition's
	/// part_dims[r].first less the two ghost rows). Sets `first_row` to the first global
	/// row of that strip. Returns -1 and a `first_row` past the grid when the row is
	/// outside it. The rule of process_swmm_node_locations, kept in one place.
	static inline int strip_owner(int row, const std::vector<int>& interior_rows, int& first_row)
	{
		int start = 0;
		for (std::size_t r = 0; r < interior_rows.size(); ++r) {
			if (row >= start && row < start + interior_rows[r]) { first_row = start; return static_cast<int>(r); }
			start += interior_rows[r];
		}
		first_row = start;
		return -1;
	}

	/// The stage TRITON gives a driven outfall: the water-surface elevation of its cell,
	/// z_cell + h, where the cell is wet by the surface solver's own test (h >= hextra),
	/// and the outfall's invert where it is not. Metres.
	static inline double driven_outfall_stage(double h, double hextra, double z_cell, double invert)
	{
		return h >= hextra ? z_cell + h : invert;
	}

	/// A stage in metres as the engine's setter expects it: in the model's length unit.
	/// A US-flow model keeps its lengths in feet (swmm_engine_length_m is the inverse).
	static inline double driven_stage_to_model_units(double stage_m, bool us)
	{
		return us ? stage_m / 0.3048 : stage_m;
	}

	/// Cubic metres per second per unit of the model's flow unit (CFS, GPM, MGD, CMS,
	/// LPS, MLD); 0 for a value outside the enum. The engine returns a link flow in the
	/// model's flow unit, and CMS is the identity, so a metric model's flows arrive
	/// unrounded.
	static inline double swmm_flow_units_m3s_per_unit(int flow_units)
	{
		switch (flow_units)
		{
			case swmm_CFS: return 0.028316846592;
			case swmm_GPM: return 3.785411784e-3 / 60.0;
			case swmm_MGD: return 3785.411784 / 86400.0;
			case swmm_CMS: return 1.0;
			case swmm_LPS: return 1.0e-3;
			case swmm_MLD: return 1000.0 / 86400.0;
			default:       return 0.0;
		}
	}

	/** @brief One driven outfall's cell: the backflow the sewer pushes back through the
	 *  outfall conduit taken from the surface, with the one-node manhole kernel's rule
	 *  (exchange_one_coupled_cell, count == 1, statement for statement).
	 *
	 *  @param q_back backflow rate, m3/s, positive, removed from the cell
	 *  @param hij    the cell's depth; on return its depth after the removal
	 *  @param qx,qy  the cell's momenta; zeroed where the cell ends below hextra
	 *  @param applied on return the rate actually removed, m3/s, positive: q_back, or
	 *                 hold*dx*dx/dt where the cell ended below EPS12 and was set to
	 *                 zero (the removal then takes what the cell had, never more)
	 *  A cell with q_back <= 0 is not touched by the caller.
	 */
	template<typename T>
	KOKKOS_INLINE_FUNCTION void driven_outfall_backflow_cell(T q_back, T dx, T dt, T hextra, T& hij, T& qx, T& qy, T& applied)
	{
		T flow = -q_back;
		T hold = hij;
		T h_src = (flow * dt) / (dx * dx);
		hij += h_src;

		//if water is below hextra, velocities are removed
		if (hij < hextra)
		{
			//negative water removed
			if (hij < EPS12)
			{
				hij = 0.0;
				flow = -hold * dx * dx / dt;
			}
			qx = 0.0;
			qy = 0.0;
		}
		applied = -flow;
	}

	/// exchange_hold.bin: header {int32 magic, version, value_width, n_nodes, n_outfalls},
	/// then int32 cell_index[n_nodes], then per TRITON step {f64 simtime_end, f64 dt,
	/// f64 hold[n_nodes], f64 new_depth[n_nodes], f64 scale[n_nodes], f64 outfall_hold[n_outfalls]}.
	/// value_width is diag_log::VALUE_WIDTH (8): the records are f64 whatever value_t is.
	static constexpr int32_t MAGIC_EXCHANGE_HOLD = 0x45484331;   // "EHC1"
	static const char* const EXCHANGE_HOLD_NAME = "exchange_hold.bin";

	/// outfall_stage.bin: header {int32 magic, version, value_width, n_items} (diag_log),
	/// then per SWMM step {f64 simtime, f64 dt, f64 stage_m[n], f64 q_out_m3s[n],
	/// f64 q_back_applied_m3s[n]}. simtime is the END time of the TRITON step the SWMM
	/// step was taken on, the side-file's stamp, so diag_log's positioner can read it.
	static inline std::size_t outfall_stage_record_bytes(int n) { return 16 + 24 * (std::size_t)n; }

	/// One outfall_stage.bin record. q_out is positive for discharge to the open water
	/// and negative for backflow; q_back_applied is the (positive) backflow rate the
	/// surface actually gave up.
	static inline std::vector<char> encode_outfall_stage_record(double simtime, double dt, const double* stage_m,
	                                                           const double* q_out_m3s, const double* q_back_applied_m3s,
	                                                           int n)
	{
		std::vector<char> b;
		b.reserve(outfall_stage_record_bytes(n));
		step_diag_put(b, &simtime, 8);
		step_diag_put(b, &dt, 8);
		if (n > 0) {
			step_diag_put(b, stage_m, 8 * (std::size_t)n);
			step_diag_put(b, q_out_m3s, 8 * (std::size_t)n);
			step_diag_put(b, q_back_applied_m3s, 8 * (std::size_t)n);
		}
		return b;
	}

	/// The inverse: reads one record of n outfalls from `b` (outfall_stage_record_bytes(n)
	/// bytes) into the three output arrays and returns its stamp.
	static inline double decode_outfall_stage_record(const char* b, int n, double* stage_m, double* q_out_m3s,
	                                                 double* q_back_applied_m3s, double* dt)
	{
		double simtime = 0.0;
		std::memcpy(&simtime, b, 8);
		if (dt) std::memcpy(dt, b + 8, 8);
		const char* p = b + 16;
		if (n > 0) {
			std::memcpy(stage_m, p, 8 * (std::size_t)n);
			std::memcpy(q_out_m3s, p + 8 * (std::size_t)n, 8 * (std::size_t)n);
			std::memcpy(q_back_applied_m3s, p + 16 * (std::size_t)n, 8 * (std::size_t)n);
		}
		return simtime;
	}

	/// A record walker that reads the first `limit` records and then reports the end of
	/// the file, so diag_log::position_binary truncates to exactly `limit` records (and
	/// validates the header on the way). The resume uses it because each SWMM step's
	/// outfall record pairs one to one with that step's exchange side-file record, so the
	/// side-file's own count is the authority for how many records belong to the
	/// resumed segment's past.
	static inline diag_log::record_reader outfall_stage_count_reader(int n, long limit)
	{
		const std::size_t bytes = outfall_stage_record_bytes(n);
		auto seen = std::make_shared<long>(0);
		return [bytes, limit, seen](std::istream& in, double& stamp) -> bool {
			if (*seen >= limit) return false;
			std::vector<char> buf(bytes);
			in.read(buf.data(), (std::streamsize)bytes);
			if (in.gcount() != (std::streamsize)bytes) return false;
			std::memcpy(&stamp, buf.data(), sizeof(double));
			++(*seen);
			return true;
		};
	}

	/// What one process holds of the driven-outfall list and its per-step state.
	/// Everything here is empty with the key absent or listing no node.
	struct driven_outfalls_t
	{
		std::string                 key;          ///< the cfg value
		std::vector<std::string>    names;        ///< list order, as written
		std::vector<int>            lines;        ///< each name's 1-based list line
		std::vector<int>            cell_row;     ///< global interior row of each node's cell
		std::vector<int>            cell_col;     ///< global interior column
		std::vector<int>            owner;        ///< the rank whose strip holds the cell
		std::vector<int>            pos;          ///< flat local index into h (swmm_pos_arr form) at the owner, -1 elsewhere
		std::vector<double>         invert_m;     ///< every rank (broadcast from rank 0), metres
		std::vector<double>         z_cell;       ///< the owner's DEM value at the cell, metres (triton.h fills)

		// Per-step values. stage_local/hold_local are the owner's reads of this step
		// (zero on every other rank); work_send/work_recv carry the one reduction.
		std::vector<double>         stage_local, hold_local;
		std::vector<double>         work_send, work_recv;
		std::vector<double>         q_back_req;   ///< rank 0 after the step, every rank after the scatter: backflow requested, m3/s
		std::vector<double>         held_q_back;  ///< every rank: the requested rate held for the TRITON steps until the next SWMM step
		std::vector<double>         resume_q_back;///< rank 0: the last kept record's requested rate at a resume
		double                      step_applied_m3 = 0.0;   ///< this rank's applied backflow volume of the TRITON step just run
		double                      step_deficit_m3 = 0.0;   ///< this rank's refused volume of that step

		// Rank 0 only: the engine's side.
		std::vector<std::string>    engine_names;
		std::vector<int>            node_idx;     ///< swmm_getIndex of each outfall
		std::vector<int>            link_idx;     ///< its one connected link
		std::vector<int>            link_sign;    ///< +1: a positive API flow runs into the outfall; -1: out of it
		std::vector<double>         stage_m, hold_m, q_out_m3s, q_back_applied_m3s;
		bool                        us_units = false;
		double                      flow_m3s_per_unit = 1.0;
		std::vector<double>         tracked_vol;  ///< rank 0: the volume SWMM moved through each outfall's link over the step just taken (model flow unit * s), swmm_substep=1 only

		int  n() const { return static_cast<int>(names.size()); }
		/// Sizes every per-outfall vector once the list is known.
		void size_state()
		{
			const std::size_t k = names.size();
			invert_m.assign(k, 0.0);
			z_cell.assign(k, 0.0);
			stage_local.assign(k, 0.0);
			hold_local.assign(k, 0.0);
			work_send.assign(2 * k, 0.0);
			work_recv.assign(2 * k, 0.0);
			q_back_req.assign(k, 0.0);
			held_q_back.assign(k, 0.0);
			resume_q_back.assign(k, 0.0);
			stage_m.assign(k, 0.0);
			hold_m.assign(k, 0.0);
			q_out_m3s.assign(k, 0.0);
			q_back_applied_m3s.assign(k, 0.0);
		}
	};


	class swmm_triton	/**< Main class for SWMM coupling. */
	{

	public:

/** @brief It initializes the simulation.
*
*  @param rank_ Subdomain id
*  @param size_ Number of subdomain
*/
		/// swmm_snapshot_keep_previous is consumed only by the clean-start
		/// disposal; it defaults to false, the removal policy an unset key means.
		/// swmm_snapshot_failed_replay is consumed only by
		/// try_restore_state_snapshot at a ".failed" marker; it defaults to
		/// false, which keeps the stop there. swmm_node_rim_from_dem only labels
		/// the rims init_swmm prints; triton.h applies the DEM rim.
		/// swmm_coupling_nodes is the coupling declaration (empty: legacy).
		/// swmm_driven_outfalls is the driven-stage outfall list (empty: none).
		void initialize(int rank, int size, std::string inp_filename, std::string project_dir, std::string output_folder, const value_t  xll, const value_t  yll, const value_t  dx, const int global_rows, const int global_cols, const MpiUtils::partition_data_t pd, const value_t manhole_diameter, const value_t manhole_loss, const bool swmm_snapshot_disable, const bool swmm_snapshot_keep_all, const bool swmm_snapshot_keep_previous = false, const bool swmm_node_rim_from_dem = false, const std::string& swmm_coupling_nodes = std::string(), const bool swmm_snapshot_failed_replay = false, const std::string& swmm_manhole_table = std::string(), const std::string& swmm_driven_outfalls = std::string());


		void end_swmm(std::string output_dir);
		void stop_on_swmm_error(int code, const char* call, const char* when, const char* report_path = nullptr);   ///< rank 0: MPI_Abort with SWMM's own message when a SWMM API call returns non-zero; with report_path (the startup calls only), close SWMM first and echo its report's ERROR lines

		// --- TRITON->SWMM exchange-series persist/replay (hotstart-resume support) ---
		// The SWMM trajectory is a deterministic function of its per-step inputs
		// (global exchange flux + dt). We durably log them every step and, on resume,
		// fast-replay 0..t_k so SWMM's .out/stats rebuild the full window.
		void open_exchange_log_truncate();                       ///< clean start: fresh side-file + header
		/// Resume: replay 0..t_k, truncate, reopen for append. `reason` (the
		/// classify_missing_snapshot verdict) is carried into the resume-event
		/// log record, not used for control flow.
		void replay_exchange_history(value_t up_to_time, int checkpoint_id = 0,
		                             const char* reason = "absent");        ///< resume: replay 0..t_k, truncate, reopen for append
		void log_exchange_step(value_t dt, const value_t* gq);   ///< append one step's (dt, exchange_q) record
		void flush_exchange_log();                               ///< flush (called at each checkpoint write)
		void close_exchange_log();                               ///< close (called at end_swmm)

		/// SWMM-side diagnostics-capture files (rank 0 writes them), declared by the
		/// capture that owns each file. They are opened by the same two events that
		/// open the exchange side-file: open_exchange_log_truncate (clean start) and
		/// position_exchange_log (either resume route), so the capture files and the
		/// side-file agree on where the live segment starts. An empty list, the state
		/// while no capture is declared, makes both hooks do nothing.
		std::vector<diag_log::capture_file*> diag_files;

		/// T1 capture of the SWMM step (cfg swmm_diag_steps, swmm_diag_node_path3_per_step,
		/// swmm_diag_links). Rank 0 only; every method returns at once on another rank.
		///
		/// declare_step_diag runs once per process after init_swmm and BEFORE the clean
		/// start or either resume route opens diag_files: it lists the nodes and links
		/// from the engine, writes the two sidecars (swmm_node_diag.nodes,
		/// swmm_link_flow_diag.links), declares each enabled file and adds it to
		/// diag_files. With every toggle off it declares nothing, so no file exists.
		void declare_step_diag(bool steps, bool node_path3_per_step, const std::string& links_key);

		/// True when a T1 file was declared.
		bool step_diag_enabled() const { return step_diag_active_; }

		/// True when this TRITON step stepped SWMM and a T1 file is declared: the one
		/// condition the per-step T1 row of triton.h opens its DIAG_TIME bracket on.
		bool step_diag_due() const { return (step_diag_active_ || substep_diag_active_ || sd_vol_ || sd_trace_) && stepped_this_step; }

		/// True when the T1b interval file is declared (the print-instant row's condition).
		bool node_path3_enabled() const { return sd_b_; }

		// --- per-sub-step capture (cfg swmm_diag_substeps, swmm_diag_substep_nodes) ---
		// Rank 0 only; every method returns at once on another rank.

		/// Declares swmm_substep_diag.bin and, when the node list is non-empty, swmm_substep_node_p3.bin
		/// with its sidecar, adds them to diag_files and registers the engine's per-sub-step
		/// callback. With `on` false it does nothing. Runs once per process after init_swmm and
		/// BEFORE the clean start or either resume route opens diag_files; the callback writes
		/// only while the file is open, so the sub-steps of a replayed resume prefix write nothing.
		void declare_substep_diag(bool on, const std::string& nodes_key);

		/// The engine's per-sub-step callback target: appends one swmm_substep_diag.bin record.
		void on_substep(double clock_s, double h_s, int trials, int n_nonconv, double p3_pos, double p3_neg,
		                int n_surcharged, int n_pond_clamped, const double* tracked_vol, int n_tracked);

		/// swmm_SubstepCallback: hands the engine's record to the model named by `user`.
		static void substep_callback(void* user, double clock_s, double h_s, int trials, int n_nonconv,
		                             double p3_pos, double p3_neg, int n_surcharged, int n_pond_clamped,
		                             const double* tracked_vol, int n_tracked)
		{
			static_cast<swmm_triton*>(user)->on_substep(clock_s, h_s, trials, n_nonconv, p3_pos, p3_neg,
			                                            n_surcharged, n_pond_clamped, tracked_vol, n_tracked);
		}

		/// Reads the getters of the SWMM step that just returned and writes the T1a,
		/// T1c and T1d records of it, adding the step to the T1b interval sums.
		/// step_end_time is the END time of the TRITON step (simtime + dt, because the
		/// call precedes simtime += dt); swmm_dt is the dt SWMM was stepped with. It
		/// writes nothing on a step where SWMM did not step.
		void capture_step_diag(double step_end_time, double swmm_dt);

		/// Writes the T1b record of the interval ending at t_end and resets the sums.
		/// The print-instant row calls it every print instant; with only_if_pending a
		/// final partial interval with no SWMM step in it writes nothing (the
		/// end-of-run close row).
		void write_node_path3_interval(double t_end, bool only_if_pending = false);

		/// Declares swmm_node_volume.bin (cfg swmm_diag_node_volume) and switches the engine's
		/// per-node volume capture on. Runs once per process after init_swmm and BEFORE the
		/// clean start or either resume route opens diag_files, so the file is opened and
		/// positioned with the exchange side-file. With `on` false it declares nothing.
		void declare_node_volume(bool on);

		/// True when swmm_node_volume.bin is declared (the print-instant row's condition).
		bool node_volume_enabled() const { return sd_vol_; }

		/// Reads the engine's per-node volume getters for the step that just returned and adds
		/// it to the interval sums. Called by capture_step_diag; writes nothing on a step in
		/// which SWMM did not step.
		void capture_node_volume_step();

		/// Writes the swmm_node_volume.bin record of the interval ending at t_end and resets
		/// the sums. The print-instant row calls it every print instant; with only_if_pending a
		/// final partial interval with no SWMM step in it writes nothing (the end-of-run row).
		void write_node_volume_interval(double t_end, bool only_if_pending = false);

		/// Declares swmm_node_trace.bin (cfg swmm_diag_node_trace) and hands the engine the traced
		/// node list. nodes_key is a path to a file of node names, one per line, in the order the
		/// records list them. Runs once per process beside declare_node_volume, for the same reason.
		/// With an empty key it declares nothing.
		void declare_node_trace(const std::string& nodes_key);

		/// True when swmm_node_trace.bin is declared.
		bool node_trace_enabled() const { return sd_trace_; }

		/// Reads the engine's node trace for the step that just returned and appends one record
		/// per routing step it ran. Called by capture_step_diag.
		void capture_node_trace_step();

		/// Declares swmm_conduit_attribution.bin (cfg swmm_diag_conduit_attribution) and switches
		/// the engine's per-conduit attribution capture on. Runs once per process beside
		/// declare_node_volume, for the same reason. With `on` false it declares nothing.
		void declare_conduit_attribution(bool on);

		/// True when swmm_conduit_attribution.bin is declared.
		bool conduit_attribution_enabled() const { return sd_ca_; }

		/// Reads the engine's attribution getters for the step that just returned and adds it to
		/// the interval. Called by capture_step_diag.
		void capture_conduit_attribution_step();

		/// Takes the engine's present state as the start of the first attribution interval
		/// (swmm_node_volume_exact=1: the pipes hold water before the first step).
		void seed_conduit_attribution();

		/// Declares swmm_conduit_momentum.bin (cfg swmm_diag_conduit_momentum) and switches the
		/// engine's record on, beside declare_conduit_attribution and for the same reason.
		void declare_conduit_momentum(bool on);

		/// True when swmm_conduit_momentum.bin is declared.
		bool conduit_momentum_enabled() const { return sd_cm_; }

		/// Adds the momentum values of the SWMM step just taken to the interval sums.
		void capture_conduit_momentum_step();

		/// Writes the swmm_conduit_momentum.bin record of the interval ending at t_end.
		void write_conduit_momentum_interval(double t_end, bool only_if_pending = false);

		/// Writes the swmm_conduit_attribution.bin record of the interval ending at t_end; with
		/// only_if_pending a final partial interval with no SWMM step in it writes nothing.
		void write_conduit_attribution_interval(double t_end, bool only_if_pending = false);

		// --- driven-stage open-water outfalls (cfg swmm_driven_outfalls) ------------
		// The list and the per-step state are in `driven`; every method below does
		// nothing when it lists no node. The collectives that move the stages and the
		// backflow between ranks are issued by triton.h (see driven_outfall_* there).

		/// What this process holds of the list and its per-step state.
		driven_outfalls_t driven;

		/// True when the key listed at least one outfall (a key naming an empty list file
		/// lists none, and then no code of this block runs). The same on every rank.
		bool driven_active() const { return !driven.names.empty(); }

		/// Rank 0: writes each outfall's stage (metres, `stage_m[n]`) through the engine's
		/// setter, before the swmm_step the stages belong to, and keeps the stages and the
		/// surface depths they were read from (`hold_m[n]`) for the step's record.
		void set_driven_stages(const double* stage_m, const double* hold_m);

		/// Rank 0, directly after swmm_step: reads each outfall's connected link flow,
		/// forms the backflow the surface is asked for and the part of it the cell can give
		/// (driven_outfall_backflow_cell on the depth the stage was read from), and appends
		/// the step's outfall_stage.bin record. step_end_time is simtime + dt of the TRITON
		/// step, swmm_dt the dt SWMM was stepped with, triton_dt the dt of the TRITON step
		/// the backflow is first applied on (the same number unless the coupling interval
		/// is above 1). Leaves the requested rates in driven.q_back_req.
		void log_driven_flows(double step_end_time, double swmm_dt, double triton_dt, double dx, double hextra);

		// --- pre-exchange depth capture (cfg swmm_diag_exchange_hold=1) ---------------
		// exchange_hold.bin, beside the exchange side-file: per TRITON step, for every
		// coupling node in coupling-node-file order, the depth of its cell before the
		// exchange (hold), the node depth the exchange used (new_depth) and the outflow
		// scale it applied (1 for a node alone in its cell, the limiter's scale in a
		// shared cell), and each driven outfall's hold. Diagnostic only: the three
		// device arrays are written by exchange_one_coupled_cell and read by nothing.
		//
		// Active only with swmm_diag_exchange_hold 1, swmm_coupling_interval 1 and
		// swmm_coupling_lag 0 (triton.h refuses the other combinations at startup,
		// and a resume): the side-file then holds one record per TRITON step, as this
		// file does.
		bool exchange_hold_active = false;

		/// Called once per process, by every rank, after initialize(), when the capture
		/// is active: sizes the per-rank arrays the exchange kernel fills and, on rank 0,
		/// the gather buffers and the file's path (beside the exchange side-file).
		void prepare_exchange_hold();

		/// Rank 0, right after log_exchange_step: maps the gathered arrays to slot order
		/// (slot k is line k of the coupling-node file) and appends the step's record.
		/// simtime_end is simtime + dt of the TRITON step, the side-file's stamp.
		void log_exchange_hold(double simtime_end, double dt);

		/// This rank's captured values, one per local coupling node (the arrays the
		/// device copies fill), and rank 0's gather buffers (global_num_of_swmm_links
		/// long, in the order the ranks hold them) and slot-ordered results.
		std::vector<value_t> hold_cap, new_depth_cap, scale_cap;
		std::vector<value_t> aux_global_hold_cap, aux_global_new_depth_cap, aux_global_scale_cap;
		std::vector<value_t> global_hold_cap, global_new_depth_cap, global_scale_cap;

		// --- full-precision state snapshot (bounds the resume cost) ---------
		// The replay above is exact but its cost grows with t_k, and the GPU sits
		// idle for its whole duration (no device vector exists until it returns).
		// The snapshot makes the restore cost independent of t_k; the replay is
		// retained as the fallback for checkpoints that have no snapshot.

		/// Write the full-precision SWMM state snapshot for this checkpoint.
		/// Rank 0 only, charged to IO_TIME by the caller. A failure warns and does
		/// not abort the live run, which is worth more than one checkpoint's
		/// snapshot; the cost lands at the next resume from this checkpoint: a
		/// stop when the writer kept a ".failed" marker, otherwise a resume from
		/// an earlier snapshot or a replay.
		void write_state_snapshot(int checkpoint_id);

		/// Resume: restore SWMM's state from this checkpoint's snapshot.
		/// The return is graduated: Restored -- continue on the snapshot;
		/// Absent -- legitimate (a checkpoint predating snapshots, or one the
		/// keep-2 retention pruned), run the replay fallback; Unreadable --
		/// present but disagreeing with this build's reader on the quantity msg
		/// names, ABORT (a wrongly falling-back resume hides a real defect
		/// behind correct numbers delivered slowly); OutputMismatch -- the
		/// snapshot loaded but the .out holds fewer periods than it claims,
		/// ABORT and do not fall back: the accumulators are already restored and
		/// a replay on top of them would double-apply the 0..t_k prefix;
		/// KilledWrite -- a ".part", ".killed" or ".failed" marker survives for
		/// this checkpoint and no published snapshot does, so the write was cut
		/// off (".part"/".killed") or failed the writer's own check (".failed"),
		/// ABORT and NOT Absent: Absent enters the replay, which does not
		/// converge at a high checkpoint index. One machine-readable line names
		/// the next step: resume from the published snapshot below (cut-off
		/// write), stop (failed write), or start clean (nothing published below);
		/// FailedWriteReplay -- a ".failed" survives, nothing is published, and
		/// the run set swmm_snapshot_failed_replay=1: run the full exchange
		/// replay with reason "write-failed". The marker stays, so every later
		/// resume at this checkpoint takes the same route.
		enum class SnapshotRestore { Restored, Absent, Unreadable, OutputMismatch,
		                             KilledWrite, FailedWriteReplay };

		SnapshotRestore try_restore_state_snapshot(int checkpoint_id, value_t up_to_time);

		/// Clean start only: dispose of the EARLIER run's snapshot artifacts
		/// (published snapshots, ".part", ".killed" and ".failed" markers) under the
		/// keep-previous policy latched at initialize(). Returns the path of a
		/// published snapshot that could not be disposed of, or "" on success;
		/// the caller stops the run on a non-empty return. Published snapshots
		/// go too because a clean start removes the earlier run's checkpoint
		/// cfgs, and a survivor could be loaded by a later resume of the new
		/// run whose own write at that checkpoint failed. Nothing is disposed of
		/// on the abort path, where a marker is the operator's evidence.
		std::string sweep_snapshot_markers();

		/// The disposal with the policy passed in, so both policies are testable
		/// without a cfg. keep_previous renames every artifact to
		/// "{name}.prev{k}"; otherwise they are removed, except a ".failed",
		/// which is renamed and kept either way: it is the evidence for a stop,
		/// and this clean start is the operator's natural response to that stop.
		/// k is ONE number for the
		/// call, one above the largest j of any "*.prev{j}" in the directory, so
		/// no rename lands on (and replaces) an existing name. Published names
		/// are handled first and the first failure stops the call; a marker
		/// failure only warns, since no marker is ever loaded as state.
		std::string dispose_snapshot_artifacts(bool keep_previous);

		/// Highest checkpoint id above checkpoint_id carrying a live marker (an
		/// exact ".part"/".killed"/".failed" name with no published snapshot at that id),
		/// or -1. Used after a restore to name the checkpoint stepped over.
		int highest_live_marker_above(int checkpoint_id) const;

		/// Classifies WHY no snapshot was available for this checkpoint
		/// (pre-snapshot-checkpoint / retention-collision / absent), for the
		/// resume-event record. Rank 0.
		const char* classify_missing_snapshot(int checkpoint_id) const;

		void local_to_global(value_t*  local, value_t*  global, int* dict);
		void global_to_local(value_t*  global, value_t*  local, int* dict);

		std::string get_output_folder() const { return output_folder; }

		// Zero-initialised so a coupled build running a cfg with no inp_filename
		// (a non-coupled case) leaves every node-count guard on its uncoupled
		// branch instead of reading indeterminate values.
		int num_of_swmm_links = 0; /**< Number of SWMM nodes connected to the surface per subdomain */
		int num_of_swmm_nodes = 0; /**< Number of SWMM total nodes */
		int global_num_of_swmm_links = 0; /**< Number of (full domain) SWMM nodes connected to the surface */

		/// Coupling interval and lag state (cfg swmm_coupling_interval, swmm_coupling_lag).
		/// Inactive at the defaults, which keeps triton.h on its one-SWMM-step-per-
		/// TRITON-step block.
		coupling_interval_t coupling_interval;

		/// cfg swmm_substep (0 or 1), set by triton.h before initialize. Handed to the
		/// engine by init_swmm after the coupling slots, written into the side-file header
		/// (V3, flags bit 0) and selecting the DSP2 step record, only when 1.
		int coupled_substep = 0;

		/// cfg swmm_book_surface_flood (0 or 1), set by triton.h before initialize. Handed
		/// to the engine by init_swmm beside the sub-step setting. Not written to the
		/// side-file header: it changes no replayed hydraulic value.
		int coupled_book_surface_flood = 0;

		/// cfg swmm_stock_ponding (0 or 1), set by triton.h before initialize. Handed to the
		/// engine by init_swmm beside the sub-step setting: 0 keeps the fork's forced canPond,
		/// 1 gives stock SWMM's rule. Not written to the side-file header: a resume must use
		/// the value the run started with, as for swmm_book_surface_flood.
		int coupled_stock_ponding = 0;

		/// cfg swmm_node_area_mean (0 or 1), set by triton.h before initialize. Handed to
		/// the engine by init_swmm beside the ponding rule: 0 keeps today's denominator in
		/// setNodeDepth, 1 divides by the mean of the first-trial and present-trial areas.
		/// Not written to the side-file header: a resume must use the value the run started
		/// with, as for swmm_book_surface_flood.
		int coupled_node_area_mean = 0;

		/// cfg swmm_exchange_end_of_step (0 or 1), set by triton.h before initialize.
		/// 1 selects the end-of-step exchange rule (DR-5) and SWMM's flow-times-step
		/// booking (DR-6); triton.h refuses it with a coupling interval above 1, a lag,
		/// swmm_substep=1 and a checkpoint start (DR-7). Handed to the engine by
		/// init_swmm beside the ponding rule. Not written to the side-file header.
		int coupled_exchange_end_of_step = 0;

		/// cfg swmm_node_volume_exact and swmm_slot_full_area_flow (0 or 1), set by triton.h
		/// before initialize and handed to the engine after the ponding switches.
		int coupled_node_volume_exact = 0;
		int coupled_slot_full_area_flow = 0;

		/// cfg swmm_test_ponded_state_consistent, swmm_test_store_drop_booked,
		/// swmm_test_min_surfarea_off and swmm_test_relaxation_converged (each 0 or 1), set by
		/// triton.h before initialize. M4 test switches, each changing one term of the engine's
		/// setNodeDepth or getFloodedDepth; handed to the engine by init_swmm beside the ponding
		/// rule. All 0 reproduces the previous landing bitwise. Not written to the side-file
		/// header: a resume must use the values the run started with.
		int coupled_test_ponded_state_consistent = 0;
		int coupled_test_store_drop_booked = 0;
		int coupled_test_min_surfarea_off = 0;
		int coupled_test_relaxation_converged = 0;

		/// cfg swmm_test_ponded_relaxed (0 or 1), swmm_test_ponded_implicit (0, 1 or 2) and
		/// swmm_test_crown_area_off (0 or 1), set and checked by triton.h before initialize;
		/// handed to the engine by init_swmm beside the M4 switches, under the same rules.
		int coupled_test_ponded_relaxed = 0;
		int coupled_test_ponded_implicit = 0;
		int coupled_test_crown_area_off = 0;

		/// Every coupled node's manhole diameter (m), in global-index order, on every rank. Kept
		/// by process_swmm_node_locations, which narrows `diameter` to this rank's nodes; init_swmm
		/// forms A_eff = pi d^2 / 4 from it for the engine.
		std::vector<value_t> global_manhole_diameter;

		/// True when SWMM stepped in the current TRITON step. It is true on every
		/// step at the defaults (the initial value is never changed there); only the
		/// interval/lag block of triton.h sets it false, on a step it skips SWMM. A
		/// per-SWMM-step writer reads it to write only on a step where SWMM stepped.
		bool stepped_this_step = true;

		std::vector<value_t> x;
		std::vector<value_t> y;
		std::vector<std::string> nodeID;
		/// Every coupled node's name, in global-index (SWMM node) order, on every rank.
		/// Kept by process_swmm_node_locations, which narrows nodeID to this rank's
		/// nodes; init_swmm needs the whole list to look each node up in the engine.
		std::vector<std::string> global_nodeID;
		/// This rank's coupled nodes' inverts, from the engine, in the model's length
		/// unit; triton.h forms the DEM-derived rim from them.
		std::vector<value_t> node_invert;
		std::vector<value_t> loss;
		std::vector<value_t> diameter;
		std::vector<value_t> max_depth;
		std::vector<value_t> new_depth;
		std::vector<value_t> aux_new_depth;
		std::vector<value_t> exchange_q;
		std::vector<value_t> aux_exchange_q;
		/// End-of-step exchange key (swmm_exchange_end_of_step=1, DR-5/DR-7): this
		/// rank's per-node A (m2) and S (m2/s) from SWMM's last step, the P (m3/s) the
		/// cell solve uses, and the last level (m), last exchange (m3/s, into the
		/// sewer) and last step length (s) the owning rank keeps to work P out.
		std::vector<value_t> coupling_a, coupling_s, coupling_p;
		std::vector<value_t> coupling_last_level, coupling_last_exchange;
		value_t coupling_last_dt = 0.0;
		int coupling_has_last = 0;

		/// End-of-step exchange key: fills coupling_p for this rank's nodes from the
		/// kept last level, exchange and step length, then saves the level now as the
		/// last level for the next step. Host only, on the owning rank.
		void prepare_exchange_end_of_step_p()
		{
			for (int i = 0; i < num_of_swmm_links; i++) {
				if (coupling_has_last == 0) {
					coupling_p[i] = 0.0;
				} else {
					const double q0 = static_cast<double>(coupling_last_exchange[i]);
					const double a = static_cast<double>(coupling_a[i]);
					const double s = static_cast<double>(coupling_s[i]);
					const double dy = static_cast<double>(new_depth[i]) -
					                  static_cast<double>(coupling_last_level[i]);
					coupling_p[i] = static_cast<value_t>(
						exchange_end_of_step_other_inflow(dy, a, static_cast<double>(coupling_last_dt), s, q0));
				}
				coupling_last_level[i] = new_depth[i];
			}
		}

		/// End-of-step exchange key: saves this step's exchange and step length as the
		/// last ones for the next step's P.
		void commit_exchange_end_of_step(value_t dt)
		{
			for (int i = 0; i < num_of_swmm_links; i++)
				coupling_last_exchange[i] =
					static_cast<value_t>(static_cast<double>(exchange_q[i]) * FT3_TO_M3_FACTOR);
			coupling_last_dt = dt;
			coupling_has_last = 1;
		}


		std::vector<int> relative_swmm_node_index;
		std::vector<int> swmm_pos_arr;
		/// This rank's coupling nodes grouped by cell (build_coupled_cell_index):
		/// offsets and node indices, pushed to the device at SWMMCELLSTART and
		/// SWMMCELLNODES for the per-cell exchange kernel.
		std::vector<int> swmm_cell_start;
		std::vector<int> swmm_cell_nodes;
		int num_of_swmm_cells = 0;
		Constants::sources_list_t swmm_cells;

		int *counts = NULL;	/**< Array to hold every subdomains cell count */
		int *displs = NULL;	/**< Position array to hold each sub domains starting point in main domain */
		value_t* global_new_depth = NULL;
		value_t* aux_global_new_depth = NULL;
		value_t* global_exchange_q = NULL;
		value_t* aux_global_exchange_q = NULL;
		value_t* global_coupling_a = NULL;
		value_t* aux_global_coupling_a = NULL;
		value_t* global_coupling_s = NULL;
		value_t* aux_global_coupling_s = NULL;
		int* node_to_rank_dict = NULL;

	private:
		std::string output_folder; /**< Output folder path from config */

		// --- exchange-series side-file (rank 0 only) for hotstart-resume replay ---
		std::string exchange_log_path;   /**< path to the durable exchange-replay side-file */
		std::ofstream exchange_log;      /**< append stream for live exchange records (rank 0) */
		int exchange_num_nodes = 0;      /**< number of global SWMM surface nodes per record */

		/// Stem for the per-checkpoint state snapshots (checkpoint id appended).
		/// Keyed per checkpoint rather than rolling, so a resume from an OLDER
		/// checkpoint cannot silently load a LATER state -- it finds no file for
		/// its id and takes the replay.
		std::string snapshot_path_stem;

		/// Latched from the cfg key of the same name in initialize(); consumed
		/// by write_state_snapshot, which runs long after initialize returns.
		bool snapshot_keep_all = false;

		/// Latched from swmm_snapshot_keep_previous, for the same reason: its
		/// consumer, the clean-start disposal, runs after initialize returns.
		bool snapshot_keep_previous = false;

		/// Latched from swmm_snapshot_failed_replay, for the same reason: its
		/// consumer, try_restore_state_snapshot, runs after initialize returns.
		bool snapshot_failed_replay = false;

		/// The output folder root (project/output/), where the T1 capture files and
		/// sidecars are written beside performance.txt. Set by init_swmm on rank 0.
		std::string capture_dir_;

		/// T1 capture state (rank 0). One capture_file per file, registered in
		/// diag_files by declare_step_diag; sd_a_ is T1a, sd_b_ T1b, sd_c_ T1c, sd_d_ T1d.
		diag_log::capture_file cf_step_, cf_node_path3_, cf_node_path3_step_, cf_link_flow_;
		bool step_diag_active_ = false;
		bool sd_a_ = false, sd_b_ = false, sd_c_ = false, sd_d_ = false;
		int sd_n_nodes_ = 0;                       ///< non-outfall node count (the sidecar's line count)
		std::vector<double>  sd_path3_;            ///< per-node path-3 volume of the step just read
		std::vector<int32_t> sd_nonconv_;          ///< non-converged ordinals of the step just read
		node_path3_interval_t sd_interval_;        ///< T1b sums since the last print instant

		/// Per-node volume capture state (rank 0). cf_node_volume_ is swmm_node_volume.bin and
		/// sd_vol_ is true when it is declared; the two buffers take the engine's per-step
		/// values (5 volumes and 3 branch counts per non-outfall node).
		diag_log::capture_file   cf_node_volume_;
		bool                     sd_vol_ = false;
		std::vector<double>      sd_vol_buf_;      ///< 5 values per non-outfall node, as the engine writes them
		std::vector<int32_t>     sd_vol_branch_;   ///< 3 counts per non-outfall node, as the engine writes them
		node_volume_interval_t   sd_vol_interval_; ///< node volume sums since the last print instant
		std::vector<double>      sd_vol_terms_;    ///< 6 values per non-outfall node, as the engine writes them
		std::vector<double>      sd_vol_agree_max_;  ///< DNV3: 1 value per non-outfall node, as the engine writes it
		std::vector<int32_t>     sd_vol_agree_over_; ///< DNV3: 1 count per non-outfall node, as the engine writes it

		/// Conduit attribution capture state (rank 0). cf_conduit_attr_ is
		/// swmm_conduit_attribution.bin and sd_ca_ is true when it is declared; the buffers take
		/// the engine's snapshot and per-step sums (3 values per attributed conduit).
		diag_log::capture_file   cf_conduit_attr_;
		bool                     sd_ca_ = false;
		std::vector<double>      sd_ca_snap_;
		std::vector<double>      sd_ca_att_;
		conduit_attribution_interval_t sd_ca_interval_;
		diag_log::capture_file   cf_conduit_momentum_;
		bool                     sd_cm_ = false;
		std::vector<double>      sd_cm_buf_;       ///< 6 values per conduit, node-major
		conduit_momentum_interval_t sd_cm_interval_;
		std::vector<double>      sd_vol_carry_;    ///< DNV4: 2 values per non-outfall node

		/// Node trace state (rank 0). cf_node_trace_ is swmm_node_trace.bin and sd_trace_ is true
		/// when it is declared; sd_trace_n_ is the traced node count and sd_trace_buf_ takes the
		/// engine's records for one swmm_step.
		diag_log::capture_file   cf_node_trace_;
		bool                     sd_trace_ = false;
		int                      sd_trace_n_ = 0;
		std::vector<double>      sd_trace_buf_;
		std::vector<int>     sd_link_idx_;         ///< SWMM link index of each T1d column
		std::vector<double>  sd_link_flow_;        ///< T1d flows of the step just read, in cfs

		/// Per-sub-step capture state (rank 0). cf_substep_ is swmm_substep_diag.bin, cf_substep_node_p3_
		/// swmm_substep_node_p3.bin; substep_diag_active_ is true when the per-step node file is declared
		/// (the only part written from the per-TRITON-step capture row).
		diag_log::capture_file cf_substep_, cf_substep_node_p3_;
		bool substep_diag_active_ = false, sdd_nodes_ = false;
		std::vector<int>     sdd_node_ordinals_;   ///< non-outfall ordinal of each listed node
		std::vector<double>  sdd_buf_;             ///< 3 values per non-outfall node, as the engine writes them
		std::vector<double>  sdd_row_;             ///< 3 values per listed node, the record's body
		std::vector<double>  sdd_vol_m3_;          ///< the callback's per-outfall volumes, positive into the outfall
		double               sd_flow_per_cfs_ = 1.0; ///< the model's flow units per cfs (T1d conversion)

		/// Latched from swmm_node_rim_from_dem. Read only by init_swmm, to label the
		/// SWMM rims it prints as replaced when triton.h is about to set every rim
		/// from the DEM instead. False keeps SWMM's rims.
		bool node_rim_from_dem = false;

		/// Driven-stage outfalls (rank 0): the append stream of outfall_stage.bin and its
		/// path. Opened beside the exchange side-file (a clean start or either resume
		/// route), flushed with it at each checkpoint write, closed with it.
		std::string outfall_stage_path_;
		std::ofstream outfall_stage_log_;

		/// exchange_hold.bin (rank 0): its path, its append stream, and the global
		/// cell index (row * global_cols + col, 0-based, the DEM's own numbering) of
		/// every coupling node in coupling-node-file order, which the file's header
		/// carries so a reader can tell which slots share a cell.
		std::string exchange_hold_path_;
		std::ofstream exchange_hold_log_;
		std::vector<int32_t> global_cell_index_;

		/// Reads the list file named by `key`, checks it against the .inp every rank
		/// reads, and fills `driven` (names, lines). Every refusal stops every rank with
		/// exit(EXIT_FAILURE) naming the file, the line and the node.
		void read_driven_outfalls(const std::string& inp_filename, const inp_coupled_list_t& parsed);

		/// Places each listed outfall in the grid: its global cell, the owning rank and
		/// the owner's flat index. Refuses (every rank, exit(EXIT_FAILURE), naming the
		/// node) a cell outside the grid, a cell that also holds a coupling node or
		/// another listed outfall.
		void process_driven_outfall_locations(const value_t xll, const value_t yll, const value_t dx,
		                                      const int global_rows, const int global_cols,
		                                      const MpiUtils::partition_data_t pd);

		/// Rank 0, after swmm_open: the engine's side of the list (node, one connected
		/// link and its orientation, invert, flow unit). Refuses with MPI_Abort a name that
		/// is no SWMM node, a node that is no OUTFALL, and an outfall with not exactly one
		/// connected link.
		void init_driven_outfalls_engine(const std::string& inp_filename, const bool us_units);

		/// Rank 0: writes the outfall_stage.nodes sidecar (names in list order).
		void write_driven_sidecar();

		std::string snapshot_path_for(int checkpoint_id) const;

		/// snapshot_save's temporary, and the name a resume renames a surviving
		/// temporary to. Neither ends in ".snapshot", so neither is counted or
		/// pruned as a published snapshot.
		std::string snapshot_part_path_for(int checkpoint_id) const;
		std::string snapshot_killed_path_for(int checkpoint_id) const;
		/// The marker snapshot_save leaves when its count pass refuses the model
		/// state (one text line) or its length check fails (the written bytes).
		std::string snapshot_failed_path_for(int checkpoint_id) const;

		/// Position the side-file for the live segment: validate the header, walk
		/// records up to up_to_time, truncate any stale tail or partial
		/// kill-record, reopen for append. With replay_steps true each record is
		/// pushed through swmm_step (the replay); with it false the records are
		/// only counted (the snapshot path has already restored their state).
		/// Both routes share this function so they agree exactly on where the
		/// live segment starts.
		long position_exchange_log(value_t up_to_time, bool replay_steps);

		int calc_swmm_node_col(value_t  node_x, value_t  xllc, value_t  cell_size_);

		int calc_swmm_node_row(value_t  node_y, value_t  yllc, value_t  cell_size_, int nrows);

		void read_inp_file(std::string inp_filename, const value_t  dx, const value_t manhole_diameter, const value_t manhole_loss, const std::string& manhole_table);


		void process_swmm_node_locations(const value_t  xll, const value_t  yll, const value_t  dx, const int global_rows, const int global_cols, const MpiUtils::partition_data_t pd);

		void init_swmm(std::string project_dir, std::string inp_filename, const bool swmm_snapshot_disable);


		int rank_;
		int size_;
		/// The cfg's swmm_coupling_nodes value, and the declaration read_inp_file makes
		/// of it on every rank; init_swmm keys the legacy-only checks on its kind.
		std::string coupling_nodes_key;
		coupling_declaration_t coupling;
		std::vector<value_t> x_all;
		std::vector<value_t> y_all;
		std::vector<std::string> nodeID_all;
		std::vector<value_t> max_depth_all;
		std::vector<std::string> junctionID_all;
		std::vector<std::string> diameter_all;
		std::vector<std::string> conduits_all;
		std::vector<std::string> conduits_node1_all;
		std::vector<std::string> conduits_node2_all;


	};





	void swmm_triton::initialize(int rank, int size, std::string inp_filename, std::string project_dir, std::string output_folder, const value_t  xll, const value_t  yll, const value_t  dx, const int global_rows, const int global_cols, const MpiUtils::partition_data_t pd, const value_t manhole_diameter, const value_t manhole_loss, const bool swmm_snapshot_disable, const bool swmm_snapshot_keep_all, const bool swmm_snapshot_keep_previous, const bool swmm_node_rim_from_dem, const std::string& swmm_coupling_nodes, const bool swmm_snapshot_failed_replay, const std::string& swmm_manhole_table, const std::string& swmm_driven_outfalls)
	{
		rank_=rank;
		size_=size;
		this->output_folder = output_folder;
		this->snapshot_keep_all = swmm_snapshot_keep_all;
		this->snapshot_keep_previous = swmm_snapshot_keep_previous;
		this->snapshot_failed_replay = swmm_snapshot_failed_replay;
		this->node_rim_from_dem = swmm_node_rim_from_dem;
		this->coupling_nodes_key = swmm_coupling_nodes;
		this->driven.key = swmm_driven_outfalls;

		read_inp_file(inp_filename,dx, manhole_diameter, manhole_loss, swmm_manhole_table);
		process_swmm_node_locations(xll, yll, dx, global_rows, global_cols, pd);
		// Branches entered only with a key: the driven-outfall list, and its cells.
		if (!swmm_driven_outfalls.empty() && driven_active())
			process_driven_outfall_locations(xll, yll, dx, global_rows, global_cols, pd);
		init_swmm(project_dir, inp_filename, swmm_snapshot_disable);
	}



	void swmm_triton::read_inp_file(std::string inp_filename, const value_t  dx, const value_t manhole_diameter, const value_t manhole_loss, const std::string& manhole_table)
	{

		std::ifstream infile(inp_filename.c_str());

		if (!infile.is_open())
		{
			std::cerr << ERROR "Error reading file: " << inp_filename.c_str() << std::endl;
			exit(EXIT_FAILURE);
		}

		infile.close();

		// The coupling declaration, decided on every rank from swmm_coupling_nodes:
		// a list file, ALL_JUNCTIONS, or nothing (the legacy derivation from the
		// [INFLOWS] FLOW lines). The branches are exclusive; resolve_coupling_nodes
		// applies the one chosen here.
		coupling = coupling_declaration_t();
		if (coupling_nodes_key.empty()) {
			coupling.kind = COUPLING_LEGACY;
		}
		else if (coupling_nodes_key == "ALL_JUNCTIONS") {
			coupling.kind = COUPLING_ALL_JUNCTIONS;
		}
		else {
			coupling.kind = COUPLING_LIST;
			coupling.path = coupling_nodes_key;
			std::ifstream list_file(coupling.path.c_str());
			if (!list_file.is_open()) {
				std::cerr << ERROR "Cannot read the coupling-node list " << coupling.path
				          << " (swmm_coupling_nodes)." << std::endl;
				exit(EXIT_FAILURE);
			}
			read_coupling_list(list_file, coupling.names, coupling.lines);
			const std::pair<int, int> rep_pair = find_repeated_name(coupling.names);
			if (rep_pair.first >= 0) {
				std::cerr << ERROR "Coupling node " << coupling.names[rep_pair.second] << " on line "
				          << coupling.lines[rep_pair.second] << " of " << coupling.path
				          << " repeats " << coupling.names[rep_pair.first] << " on line "
				          << coupling.lines[rep_pair.first]
				          << " (SWMM compares node names case-insensitively)." << std::endl;
				exit(EXIT_FAILURE);
			}
		}

		// [COORDINATES], [JUNCTIONS], [INFLOWS] and [POLLUTANTS] are read with SWMM's
		// own section rule and tokenizer in every branch; the coupled list is then the
		// declaration's (see resolve_coupling_nodes). init_swmm checks it against the engine.
		infile.open(inp_filename.c_str());
		inp_coupled_list_t parsed = read_inp_sections(infile);
		infile.close();
		parsed.names = resolve_coupling_nodes(coupling, parsed);

		// Coordinate contract: SWMM's [COORDINATES] are map coordinates, tied to no flow
		// unit, and TRITON places each node in its DEM's grid from them. So they must be
		// in the DEM's coordinate system in every model, SI or US, and are used as read.
		for (std::size_t j = 0; j < parsed.coord_names.size(); ++j) {
			nodeID_all.push_back(parsed.coord_names[j]);
			x_all.push_back(parsed.coord_x[j]);
			y_all.push_back(parsed.coord_y[j]);
		}
		for (std::size_t j = 0; j < parsed.junction_names.size(); ++j) {
			junctionID_all.push_back(parsed.junction_names[j]);
			max_depth_all.push_back(parsed.junction_max_depth[j]);
		}
		nodeID = parsed.names;

		// The driven-outfall list: read only with the key set.
		if (!driven.key.empty()) read_driven_outfalls(inp_filename, parsed);

		num_of_swmm_nodes=nodeID_all.size();
		global_num_of_swmm_links=nodeID.size();
		int nJunctions=junctionID_all.size();

		x.resize(global_num_of_swmm_links);
		y.resize(global_num_of_swmm_links);
		max_depth.resize(global_num_of_swmm_links);
		loss.resize(global_num_of_swmm_links);
		diameter.resize(global_num_of_swmm_links);

		// Find the coordinates (x, y) of the nodes connected to the surface. Names
		// compare case-insensitively, as SWMM's own lookup does; the first entry wins.
		// A DECLARED node with no [COORDINATES] entry stops the run on every rank,
		// since it would otherwise be placed at (0, 0); the legacy branch keeps its
		// behaviour.
		for (int i = 0; i < global_num_of_swmm_links; i++) {
			 bool found = false;
			 for (int j = 0; j < num_of_swmm_nodes; j++) {
				  if (swmm_upper(nodeID[i]) == swmm_upper(nodeID_all[j])) {
						x[i] = x_all[j];
						y[i] = y_all[j];
						found = true;
						break;
				  }
			 }
			 if (!found && coupling.kind != COUPLING_LEGACY) {
				  std::cerr << ERROR "Coupling node " << nodeID[i]
				            << " has no [COORDINATES] entry in " << inp_filename << "." << std::endl;
				  exit(EXIT_FAILURE);
			 }
		}

		// The parsed [JUNCTIONS] depth of each coupled node. It is provisional: init_swmm
		// replaces it with SWMM's full depth wherever the two differ.
		for (int i = 0; i < global_num_of_swmm_links; i++) {
			 for (int j = 0; j < nJunctions; j++) {
				  if (swmm_upper(nodeID[i]) == swmm_upper(junctionID_all[j])) {
						max_depth[i] = max_depth_all[j];
						break;
				  }
			 }
		}
		// With swmm_manhole_table set, each coupling node takes the two values of its
		// table row and the two constants are not read for any node; this happens
		// before process_swmm_node_locations, so each value travels with its node to
		// the one rank that owns it. With the key empty the loop below is the
		// constant fill every earlier build ran.
		if (!manhole_table.empty()) {
			load_manhole_table(manhole_table, nodeID, dx, rank_, diameter, loss);
		}
		else {
	//to be changed in the future, mainly the diameter
		for (int i = 0; i < global_num_of_swmm_links; i++) {
			loss[i]=manhole_loss;
			//diameter[i]=min(0.5*dx,1.2); //1.2=4 ft. Can range from 1.2m to 1.8m (4ft to 6ft)0.5dx is just to avoid numerical instabilities.
			diameter[i]=manhole_diameter;
		}

		if (manhole_diameter > dx){
			if (rank_ == 0){
				std::cerr << WARN "Manhole diameter is greater than grid resolution. This may cause numerical instabilities" << std::endl;
			}
		}
		}

		if (rank_ == 0){
			std::cerr << IN "SWMM inp file read" << std::endl;
		}

	}


	void swmm_triton::process_swmm_node_locations(const value_t  xll, const value_t  yll, const value_t  dx, const int global_rows, const int global_cols, const MpiUtils::partition_data_t pd)
	{

		Constants::sources_list_t global_swmm_cells;

		//copy first all the global vectors to a local copy and assign them zero size
		std::vector<value_t> global_node_swmm_x = x;
		std::vector<value_t> global_node_swmm_y = y;
		global_nodeID = nodeID;
		std::vector<value_t> global_max_depth = max_depth;
		std::vector<value_t> global_loss = loss;
		std::vector<value_t> global_diameter = diameter;
		global_manhole_diameter = diameter;


		x.resize(0);
		y.resize(0);
		nodeID.resize(0);
		max_depth.resize(0);
		loss.resize(0);
		diameter.resize(0);

		num_of_swmm_links = 0;

		std::vector<int> node_swmm_rows, node_swmm_cols;

		node_swmm_rows.assign(global_num_of_swmm_links, -1);
		node_swmm_cols.assign(global_num_of_swmm_links, -1);
		global_cell_index_.assign(global_num_of_swmm_links, -1);


		int exit_failure=0;
		for (int i = 0; i < global_num_of_swmm_links; ++i)
		{

			node_swmm_cols[i] = calc_swmm_node_col(global_node_swmm_x[i], xll, dx);
			node_swmm_rows[i] = calc_swmm_node_row(global_node_swmm_y[i], yll, dx, global_rows);

			if(node_swmm_cols[i] >= global_cols || node_swmm_rows[i] >= global_rows || node_swmm_cols[i]<0 || node_swmm_rows[i]<0){
				std::cerr << ERROR "Node_swmm " << global_nodeID[i]  << " is out of bounds" << std::endl;
				exit_failure=1;
			}
			global_cell_index_[i] = node_swmm_rows[i] * global_cols + node_swmm_cols[i];
			std::pair<int, int> scell(node_swmm_rows[i]+ GHOST_CELL_PADDING, node_swmm_cols[i]+ GHOST_CELL_PADDING);
			global_swmm_cells.push_back(scell);
			// Several coupling nodes may share a cell: the exchange kernel runs one
			// thread per cell (build_coupled_cell_index), so they are not refused here.
		}


		for (int i = 0; i < global_num_of_swmm_links; ++i)
		{
			int srank = 0;
			int prev_rows_sum = 0;

			if(size_ > 1){
				int node_swmm_row = node_swmm_rows[i];
				int rows_sum = pd.part_dims[0].first - 2 * GHOST_CELL_PADDING;

				if(node_swmm_row >= rows_sum){
					for(int j=1; j<size_; j++){
						prev_rows_sum = rows_sum;
						rows_sum += pd.part_dims[j].first - 2 * GHOST_CELL_PADDING;
						if(node_swmm_row < rows_sum){
							srank = j;
							break;
						}
					}
				}
			}
			node_swmm_rows[i] = node_swmm_rows[i] - prev_rows_sum + GHOST_CELL_PADDING;
			node_swmm_cols[i] = node_swmm_cols[i] + GHOST_CELL_PADDING;

			if (rank_ == srank)
			{
				relative_swmm_node_index.push_back(i);
				x.push_back(global_node_swmm_x[i]);
				y.push_back(global_node_swmm_y[i]);
				nodeID.push_back(global_nodeID[i]);
				max_depth.push_back(global_max_depth[i]);
				loss.push_back(global_loss[i]);
				diameter.push_back(global_diameter[i]);
				std::pair<int, int> scell(node_swmm_rows[i], node_swmm_cols[i]);
				swmm_cells.push_back(scell);
				swmm_pos_arr.push_back(scell.first*(global_cols+2*GHOST_CELL_PADDING) + scell.second);
				num_of_swmm_links++;
			}
		}

		new_depth.resize(num_of_swmm_links);
		exchange_q.resize(num_of_swmm_links);
		coupling_a.assign(num_of_swmm_links, 0.0);
		coupling_s.assign(num_of_swmm_links, 0.0);
		coupling_p.assign(num_of_swmm_links, 0.0);
		coupling_last_level.assign(num_of_swmm_links, 0.0);
		coupling_last_exchange.assign(num_of_swmm_links, 0.0);
		coupling_last_dt = 0.0;
		coupling_has_last = 0;
		num_of_swmm_cells = build_coupled_cell_index(swmm_pos_arr, swmm_cell_start, swmm_cell_nodes);

		if(exit_failure) exit(EXIT_FAILURE);

		if (rank_ == 0){
			std::cerr << IN "SWMM node locations processed" << std::endl;
		}

	}


	void swmm_triton::init_swmm(std::string project_dir, std::string inp_filename, const bool swmm_snapshot_disable)
	{

		//initialize to zero all the exchange_q values and new_depth values
		std::fill(exchange_q.begin(), exchange_q.end(), 0.0); //local variables
		std::fill(new_depth.begin(), new_depth.end(), 0.0); //local variables

		// Every coupled node's rim and invert, by global index: filled from the engine on
		// rank 0 below and broadcast to every rank, because only rank 0 runs SWMM.
		std::vector<double> rim_global(global_num_of_swmm_links, 0.0);
		std::vector<double> invert_global(global_num_of_swmm_links, 0.0);

		if (counts != NULL)
			delete[] counts;
		if (displs != NULL)
			delete[] displs;

		if (rank_ == 0)
			counts = new int[size_];
		MPI_Gather(&num_of_swmm_links, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);

		if (rank_ == 0)
		{
			displs = new int[size_];
			displs[0] = 0;

			for (int i = 1; i < size_; i++)
			{
				displs[i] = displs[i - 1] + (long long)counts[i - 1];
			}

		}
		if(rank_==0){
			node_to_rank_dict = new int[global_num_of_swmm_links];
		}

		MPI_Gatherv(relative_swmm_node_index.data(), num_of_swmm_links, MPI_INT, node_to_rank_dict, counts, displs, MPI_INT, 0, MPI_COMM_WORLD);


		if(rank_==0){
			global_new_depth = new value_t[global_num_of_swmm_links];
			aux_global_new_depth = new value_t[global_num_of_swmm_links];
			global_exchange_q = new value_t[global_num_of_swmm_links];
			aux_global_exchange_q = new value_t[global_num_of_swmm_links];

			for(int i=0;i<global_num_of_swmm_links;i++){
				global_new_depth[i]=0.0;
				aux_global_new_depth[i]=0.0;
				global_exchange_q[i]=0.0;
				aux_global_exchange_q[i]=0.0;

			}
			if (coupled_exchange_end_of_step != 0) {
				global_coupling_a = new value_t[global_num_of_swmm_links];
				aux_global_coupling_a = new value_t[global_num_of_swmm_links];
				global_coupling_s = new value_t[global_num_of_swmm_links];
				aux_global_coupling_s = new value_t[global_num_of_swmm_links];
				for (int i = 0; i < global_num_of_swmm_links; i++) {
					global_coupling_a[i] = 0.0;
					aux_global_coupling_a[i] = 0.0;
					global_coupling_s[i] = 0.0;
					aux_global_coupling_s[i] = 0.0;
				}
			}

    		std::string filenameWithoutPath = inp_filename.substr(inp_filename.find_last_of("/\\") + 1);
			std::string filenameWithoutExtension = filenameWithoutPath.substr(0, filenameWithoutPath.rfind("."));

			std::string root_dir(project_dir + "/" + output_folder + "/");
			capture_dir_ = root_dir;
			std::string output_dir_swmm = project_dir + "/" + output_folder + "/swmm/";


			DIR* dir;
			if(output_dir_swmm.empty())
			{
				dir = opendir(".");
			}
			else
			{
				dir = opendir(root_dir.c_str());
			}
			if (!dir)
			{
				mkdir(root_dir.c_str(), S_IRWXU);
				mkdir(output_dir_swmm.c_str(), S_IRWXU);
			}
			else
			{
				closedir(dir);
				DIR *dir2;
				dir2 = opendir(output_dir_swmm.c_str());
				if (!dir2)
				{
					mkdir(output_dir_swmm.c_str(), S_IRWXU);
				}
				else
				{
					closedir(dir2);
				}
			}

			std::string report_filename = output_dir_swmm + filenameWithoutExtension + ".rpt";
			std::string binary_filename = output_dir_swmm + filenameWithoutExtension + ".out";

			// Durable side-file logging the per-step TRITON->SWMM exchange series, so that a
			// hotstart-resumed allocation can fast-replay 0..t_k and rebuild a full-window
			// hydraulics.rpt/.out instead of a truncated post-checkpoint segment.
			exchange_log_path = output_dir_swmm + filenameWithoutExtension + "_exchange_replay.bin";
			// Per-checkpoint state snapshots live beside the side-file in the same
			// swmm/ subtree, so anything that preserves one preserves the other.
			// An empty stem (swmm_snapshot_disable, or no surface nodes) is the
			// single signal both the writer and the restore path test.
			if (!swmm_snapshot_disable)
			{
				snapshot_path_stem = output_dir_swmm + filenameWithoutExtension + "_state";
			}
			else
			{
				std::cerr << WARN "SWMM state snapshots DISABLED by cfg "
				             "(swmm_snapshot_disable=1).\n"
				          << "         Any hotstart resume will take the exchange-replay "
				             "fallback and record reason `absent`."
				          << std::endl;
			}
			exchange_num_nodes = global_num_of_swmm_links;

			// SWMM keeps the input, report and binary output names cut to MAXFNAME
			// characters (openFiles) and opens the binary output by the cut name, so a
			// longer .out path is written without its extension. Stock getAbsolutePath
			// also copies the input path into the MAXFNAME+1 byte global InpDir with no
			// bound: as given when SWMM's isRelativePath calls it absolute (a leading '/'
			// or '\\', or a ':' anywhere), resolved by realpath otherwise. It overwrites
			// the report flags after it. Measure both forms and refuse before swmm_open.
			{
				const bool inp_swmm_relative =
					!(inp_filename.find(':') != std::string::npos
					  || (!inp_filename.empty() && (inp_filename[0] == '/' || inp_filename[0] == '\\')));
				std::error_code inp_resolve_ec;
				const std::string inp_resolved = inp_swmm_relative
					? std::filesystem::canonical(inp_filename, inp_resolve_ec).string()
					: std::string();
				const std::string* swmm_names[4] = {&inp_filename, &inp_resolved, &report_filename, &binary_filename};
				const char* swmm_roles[4] = {"input (as given)", "input (as SWMM resolves it)", "report", "binary output"};
				bool path_refused = false;
				for (int k = 0; k < 4; k++) {
					if (swmm_names[k]->size() > (size_t)MAXFNAME) {
						std::cerr << ERROR "SWMM " << swmm_roles[k] << " file path is "
						          << swmm_names[k]->size() << " characters; SWMM accepts at most "
						          << MAXFNAME << ":\n         " << *swmm_names[k] << "\n"
						          << "         Shorten the run directory." << std::endl;
						path_refused = true;
					}
				}
				if (path_refused) MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}

			// SWMM reports a rejected input (a missing external time-series file, a bad
			// [OPTIONS] keyword, anything its own validation finds after read_inp_file
			// passed) only through these two return codes. Ignored, SWMM stays in its
			// error state and every later step returns at once without routing, so the
			// coupled run would complete against a sewer that never moves.
			const int swmm_open_rc =
			swmm_open(inp_filename.c_str(), report_filename.c_str(), binary_filename.c_str());
			stop_on_swmm_error(swmm_open_rc, "swmm_open", "while reading and validating the SWMM input",
			                   report_filename.c_str());
			stop_on_swmm_error(swmm_start(TRUE), "swmm_start", "while starting the SWMM analysis",
			                   report_filename.c_str());

			// Each coupled node's rim, from the engine that routes the model. SWMM raises a
			// node's full depth to the crown of its highest connecting link, so a junction
			// recorded at 0 under a 1.2 m pipe is 1.2 m deep to SWMM; the recorded token
			// would give TRITON a rim of 0, and the exchange law would then push water from
			// the node onto a dry street whenever the pipe holds any. Ineligible nodes stop
			// the run here, before any checkpoint is read or written: a coupled node that is
			// not a JUNCTION, or a list that is not SWMM's FLOW-inflow set in SWMM's order.
			static const char* node_type_name[] = {"JUNCTION", "OUTFALL", "STORAGE", "DIVIDER"};
			std::vector<int> swmm_index(global_num_of_swmm_links, -1);
			std::vector<int> has_flow(global_num_of_swmm_links, 0);
			int refused = 0;
			// A US-unit model returns its lengths in feet; both are put in metres here,
			// on rank 0, before the broadcast, so no other rank needs the unit system and
			// the DEM rim (z_cell - invert) subtracts metres from metres.
			const bool us_units = swmm_flow_units_are_us(static_cast<int>(swmm_getValue(swmm_FLOWUNITS, 0)));
			for (int i = 0; i < global_num_of_swmm_links; i++) {
				const int idx = swmm_getIndex(swmm_NODE, global_nodeID[i].c_str());
				swmm_index[i] = idx;
				if (idx < 0) {
					std::cerr << ERROR "Coupled node " << global_nodeID[i]
					          << " is not a node of the SWMM model." << std::endl;
					refused = 1;
					continue;
				}
				const int type = static_cast<int>(swmm_getValue(swmm_NODE_TYPE, idx));
				if (type != swmm_JUNCTION) {
					std::cerr << ERROR "Coupled node " << global_nodeID[i] << " is a SWMM "
					          << ((type >= 0 && type <= 3) ? node_type_name[type] : "non-junction")
					          << " node; this build couples JUNCTION nodes only." << std::endl;
					refused = 1;
					continue;
				}
				if (coupling.kind == COUPLING_LEGACY) has_flow[i] = routing_nodeHasFlowInflow(idx);
				invert_global[i] = swmm_engine_length_m(swmm_getValue(swmm_NODE_ELEV, idx), us_units);
				double token = 0.0;
				for (std::size_t j = 0; j < junctionID_all.size(); j++) {
					if (swmm_upper(junctionID_all[j]) == swmm_upper(global_nodeID[i])) {
						token = max_depth_all[j];
						break;
					}
				}
				rim_global[i] = coupled_node_rim_m(token, swmm_getValue(swmm_NODE_MAXDEPTH, idx), us_units);
			}
			if (refused) MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);

			// The FLOW-inflow half of the check (each entry has a FLOW inflow; the list is
			// as long as SWMM's FLOW-inflow set) runs only in the legacy branch, where the
			// list IS that set. Under a declaration no FLOW-inflow fact may refuse a
			// coupling node, so every entry is passed as qualifying and the count as the
			// list's own, which leaves only the order test live.
			int swmm_flow_count = global_num_of_swmm_links;
			if (coupling.kind == COUPLING_LEGACY) {
				swmm_flow_count = 0;
				for (int j = 0; j < swmm_getCount(swmm_NODE); j++) swmm_flow_count += routing_nodeHasFlowInflow(j);
			}
			else {
				std::fill(has_flow.begin(), has_flow.end(), 1);
			}
			const coupled_list_check_t chk =
				check_coupled_list_against_swmm(swmm_index, has_flow, swmm_flow_count);
			if (!chk.ok) {
				std::cerr << ERROR << (coupling.kind == COUPLING_LEGACY
				                           ? "TRITON's coupled-node list does not match SWMM's FLOW-inflow nodes: "
				                           : "TRITON's coupling nodes are not in SWMM's node order: ");
				if (chk.entry >= 0)
					std::cerr << "entry " << chk.entry << " (" << global_nodeID[chk.entry] << "): ";
				std::cerr << chk.reason << "." << std::endl;
				MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}

			// A coupled run with no coupling node would open and start SWMM, never step,
			// close or report it, and finish with RC 0 as an uncoupled surface run. Stop
			// here instead -- after the declaration's checks, and after swmm_open, so a
			// model SWMM itself rejects still stops first with SWMM's own error text.
			if (global_num_of_swmm_links == 0) {
				std::cerr << ERROR "SWMM model " << inp_filename << " couples no node: ";
				if (coupling.kind == COUPLING_LIST)
					std::cerr << "the list " << coupling.path << " names no node";
				else if (coupling.kind == COUPLING_ALL_JUNCTIONS)
					std::cerr << "the model has no junction";
				else
					std::cerr << "no [INFLOWS] line gives a node a FLOW inflow and no swmm_coupling_nodes is given";
				std::cerr << ". Declare coupling nodes with swmm_coupling_nodes, or omit inp_filename"
				             " for a surface-only run.";
				if (driven_active())
					std::cerr << " swmm_driven_outfalls lists " << driven.n()
					          << " outfall(s) but a driven outfall needs at least one coupling node:"
					             " the run is refused rather than coupled through outfalls alone.";
				std::cerr << std::endl;
				MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}

			// The driven outfalls' engine side: the node, its one connected link and the
			// link's orientation, the invert and the flow unit. After the zero-node refusal
			// above, so a model with no coupling node stops there first.
			if (driven_active()) init_driven_outfalls_engine(inp_filename, us_units);

			// Activate the coupling: each node's exchange slot, in SWMM node-index order,
			// before any step, replay or snapshot restore reads it.
			const int slot_rc = routing_setCouplingNodes(swmm_index.data(), global_num_of_swmm_links);
			if (slot_rc != 0) {
				std::cerr << ERROR "SWMM could not set the coupling-node slots (error code " << slot_rc
				          << ")." << std::endl;
				MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}

			// The sub-step setting, handed to the engine at the same point: before any
			// step, replay or snapshot restore. Configuration, rebuilt on every open.
			swmm_setCoupledSubstep(coupled_substep);
			swmm_setSurfaceFloodBooking(coupled_book_surface_flood);
			swmm_setStockPonding(coupled_stock_ponding);
			swmm_setNodeAreaMean(coupled_node_area_mean);
			swmm_setExchangeEndOfStep(coupled_exchange_end_of_step);
			if (coupled_exchange_end_of_step != 0) {
				// Before the first SWMM step, A is MinSurfArea and S is 0 (DR-7):
				// read them from the engine in the same slot order the depths use.
				const int init_rc = swmm_getNodeCouplingCoeffs(global_coupling_a, global_coupling_s,
				                                               global_num_of_swmm_links);
				if (init_rc != global_num_of_swmm_links) {
					std::cerr << ERROR "SWMM returned " << init_rc << " of " << global_num_of_swmm_links
					          << " coupling nodes' initial A and S (swmm_exchange_end_of_step=1)." << std::endl;
					MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
				}
				// The first step's level now is the model's initial depth, so the kept
				// last level starts from it and the first level change (y - y_init) is
				// right for P on the second step. Handed to the owners with A and S.
				for (int i = 0; i < global_num_of_swmm_links; i++) {
					const double d0 = swmm_engine_length_m(
					    swmm_getValue(swmm_NODE_DEPTH, swmm_index[i]), us_units);
					global_new_depth[i] = static_cast<value_t>(d0);
				}
			}
			// The M4 test switches and A_eff = pi d^2 / 4 per coupling node, from the manhole
			// diameters read above (swmm_manhole_table or the constant), at the same point.
			// A_eff is read by the engine only under swmm_test_ponded_state_consistent.
			if (swmm_setTestSwitches(coupled_test_ponded_state_consistent, coupled_test_store_drop_booked,
			                         coupled_test_min_surfarea_off, coupled_test_relaxation_converged) != 0) {
				std::cerr << ERROR "SWMM refused the swmm_test_* switches." << std::endl;
				MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}
			if (swmm_setRepairSwitches(coupled_test_ponded_relaxed, coupled_test_ponded_implicit,
			                           coupled_test_crown_area_off) != 0) {
				std::cerr << ERROR "SWMM refused the ponding and full-pipe repair switches." << std::endl;
				MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}
			{
				// After the ponding settings, which the engine refuses beside the update.
				const int nv_rc = swmm_setNodeVolumeExact(coupled_node_volume_exact);
				if (nv_rc != 0) {
					std::cerr << ERROR "SWMM refused swmm_node_volume_exact=1 (code " << nv_rc
					          << ": 1 SURCHARGE_METHOD is not SLOT, 2 a ponding setting, 3 a Type1 pump on a junction)."
					          << std::endl;
					MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
				}
				if (swmm_setSlotFullAreaFlow(coupled_slot_full_area_flow) != 0) {
					std::cerr << ERROR "SWMM refused swmm_slot_full_area_flow=1: SURCHARGE_METHOD is not SLOT."
					          << std::endl;
					MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
				}
			}
			{
				std::vector<int> a_eff_node;
				std::vector<double> a_eff_m2;
				for (int i = 0; i < global_num_of_swmm_links; i++) {
					const double d = static_cast<double>(global_manhole_diameter[i]);
					if (!(d > 0.0)) continue;
					a_eff_node.push_back(swmm_index[i]);
					a_eff_m2.push_back(0.25 * 3.14159265358979323846 * d * d);
				}
				if (coupled_test_ponded_state_consistent != 0 &&
				    (int)a_eff_node.size() != global_num_of_swmm_links) {
					std::cerr << ERROR "swmm_test_ponded_state_consistent needs a manhole diameter above zero "
					          << "at every coupling node." << std::endl;
					MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
				}
				if (swmm_setNodeEffectiveArea(a_eff_node.data(), a_eff_m2.data(), (int)a_eff_node.size()) != 0) {
					std::cerr << ERROR "SWMM refused the coupling nodes' effective ponded areas." << std::endl;
					MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
				}
			}

			// The driven outfalls' links, tracked for their volume over the sub-steps of each
			// step (swmm_substep=1 with a driven list only), at the same point: log_driven_flows
			// reads that volume in place of the last sub-step's flow.
			if (coupled_substep != 0 && driven_active()) {
				const int trk_rc = swmm_setTrackedLinks(driven.link_idx.data(), driven.n());
				if (trk_rc != 0) {
					std::cerr << ERROR "SWMM could not track the driven outfalls' links (error code " << trk_rc
					          << ")." << std::endl;
					MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
				}
			}

			// One line naming the declaration used and the coupled count, so the legacy
			// fallback is visible on every run.
			if (coupling.kind == COUPLING_LIST)
				std::cerr << IN "SWMM coupling nodes: " << global_num_of_swmm_links << ", listed in "
				          << coupling.path << std::endl;
			else if (coupling.kind == COUPLING_ALL_JUNCTIONS)
				std::cerr << IN "SWMM coupling nodes: " << global_num_of_swmm_links
				          << ", all junctions (swmm_coupling_nodes = ALL_JUNCTIONS)" << std::endl;
			else
				std::cerr << IN "SWMM coupling nodes: " << global_num_of_swmm_links
				          << ", derived from the [INFLOWS] FLOW lines (legacy: no swmm_coupling_nodes given)"
				          << std::endl;
			if (coupling.kind != COUPLING_LEGACY) {
				// Disclosure only: a declared node that also carries a FLOW inflow keeps it,
				// summed with the exchange. This reads the inflow and changes no set.
				std::string with_flow;
				for (int i = 0; i < global_num_of_swmm_links; i++)
					if (routing_nodeHasFlowInflow(swmm_index[i])) with_flow += " " + global_nodeID[i];
				if (!with_flow.empty())
					std::cerr << INFO "Coupling nodes that also carry a FLOW inflow, applied with the exchange:"
					          << with_flow << std::endl;
			}

			char rim_line[512];
			for (int i = 0; i < global_num_of_swmm_links; i++) {
				std::snprintf(rim_line, sizeof(rim_line), "SWMM coupled node %s: rim %.17g, invert %.17g%s",
				              global_nodeID[i].c_str(), rim_global[i], invert_global[i],
				              node_rim_from_dem ? " (replaced by the DEM rim)" : "");
				std::cerr << IN << rim_line << std::endl;
			}

			std::cerr << IN "SWMM initialized" << std::endl;
		}

		// Every rank needs its own nodes' rims, but only rank 0 can ask SWMM. The
		// broadcast is on ENSIFY_COMM_WORLD so an ensemble member exchanges only with
		// its own ranks.
		if (global_num_of_swmm_links > 0) {
			MPI_Bcast(rim_global.data(), global_num_of_swmm_links, MPI_DOUBLE, 0, ENSIFY_COMM_WORLD);
			MPI_Bcast(invert_global.data(), global_num_of_swmm_links, MPI_DOUBLE, 0, ENSIFY_COMM_WORLD);
			// The driven outfalls' inverts, from the engine on rank 0 to the owner of each cell.
			if (driven_active()) MPI_Bcast(driven.invert_m.data(), driven.n(), MPI_DOUBLE, 0, ENSIFY_COMM_WORLD);
		}
		node_invert.resize(num_of_swmm_links);
		for (int k = 0; k < num_of_swmm_links; k++) {
			max_depth[k] = static_cast<value_t>(rim_global[relative_swmm_node_index[k]]);
			node_invert[k] = static_cast<value_t>(invert_global[relative_swmm_node_index[k]]);
		}
		// End-of-step exchange key (DR-7): the initial A and S reach the owners the way
		// the depths do, in their local node order. Collective, when the key is on.
		if (coupled_exchange_end_of_step != 0 && global_num_of_swmm_links > 0) {
			if (rank_ == 0) {
				global_to_local(global_new_depth, aux_global_new_depth, node_to_rank_dict);
				global_to_local(global_coupling_a, aux_global_coupling_a, node_to_rank_dict);
				global_to_local(global_coupling_s, aux_global_coupling_s, node_to_rank_dict);
			}
			MPI_Scatterv(aux_global_new_depth, counts, displs, MPI_DATA_TYPE,
			             new_depth.data(), num_of_swmm_links, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
			MPI_Scatterv(aux_global_coupling_a, counts, displs, MPI_DATA_TYPE,
			             coupling_a.data(), num_of_swmm_links, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
			MPI_Scatterv(aux_global_coupling_s, counts, displs, MPI_DATA_TYPE,
			             coupling_s.data(), num_of_swmm_links, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
		}

	}

	// Stops the whole run when a SWMM API call returns non-zero, printing SWMM's own
	// code and message. Rank 0 only (init_swmm, the per-step solve, the replay walk),
	// so MPI_Abort and not exit(): a rank-0-only exit() would hang every other rank at
	// the next collective. A zero code returns at once, so a healthy run is unchanged.
	//
	// report_path is passed by the two startup calls only. For a per-line input error
	// (ERROR 2xx) swmm_getError returns just "ERROR 200", and the line naming the
	// problem is only in the report's buffered stream, which an abort discards; so
	// SWMM is closed first (flushing the report) and the report's error lines are
	// echoed. Deliberately NOT after a swmm_step failure: closing mid-run without
	// swmm_end skips the output and routing close, which SWMM does not document, and
	// a step's message already reaches swmm_getError.
	void swmm_triton::stop_on_swmm_error(int code, const char* call, const char* when, const char* report_path)
	{
		if (code == 0) return;
		char swmm_msg[MAXMSG + 1];
		swmm_msg[0] = '\0';
		swmm_getError(swmm_msg, MAXMSG);
		std::cerr << ERROR "SWMM " << call << " returned error code " << code << " " << when << ":\n"
		          << "         " << swmm_msg << "\n"
		          << "         Stopping the run. With SWMM in an error state every later swmm_step\n"
		          << "         returns at once without routing, so continuing would complete the\n"
		          << "         coupled simulation against a sewer that never moves."
		          << std::endl;
		if (report_path != nullptr) {
			swmm_close();
			echo_swmm_report_errors(report_path, std::cerr);
		}
		MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
	}

	void swmm_triton::end_swmm(std::string output_dir)
	{
		if(rank_==0){
			close_exchange_log();
			swmm_end();
			swmm_report(output_dir.c_str());
			swmm_close();
		}
	}


	// ---------------------------------------------------------------------------
	// Exchange-series side-file (hotstart-resume replay support). Rank 0 only.
	//
	// File layout:
	//   header : int32 magic (= EXCHANGE_LOG_MAGIC_V2) ; int32 num_nodes ;
	//            int32 value_width (= sizeof(value_t) in the writing build)
	//   record : value_t dt ; value_t exchange_q[0..num_nodes-1]   (one per TRITON step)
	//
	// Clean start: truncate the file and write a fresh header.
	// Resume: replay records 0..t_k through swmm_step (rebuilding SWMM's .out/stats
	// for the full window), truncate any stale/partial tail, then reopen for append
	// so the live segment t_k..end continues the series.
	// ---------------------------------------------------------------------------

	void swmm_triton::open_exchange_log_truncate()
	{
		if (rank_ != 0) return;
		exchange_log.close();
		exchange_log.open(exchange_log_path, std::ios::binary | std::ios::trunc);
		if (!exchange_log.is_open())
		{
			std::cerr << ERROR "Could not open SWMM exchange-replay side-file for writing: "
			          << exchange_log_path << std::endl;
			exit(EXIT_FAILURE);
		}
		write_exchange_log_header(exchange_log, static_cast<int32_t>(exchange_num_nodes),
		                          coupled_substep != 0 ? EXCHANGE_LOG_FLAG_SUBSTEP : 0);
		exchange_log.flush();
		// Clean start of the declared capture files, beside the side-file's own.
		diag_log::open_clean_all(diag_files);
		// The pre-exchange depth capture starts clean with the side-file it pairs with.
		if (exchange_hold_active)
		{
			exchange_hold_log_.close();
			exchange_hold_log_.open(exchange_hold_path_, std::ios::binary | std::ios::trunc);
			if (!exchange_hold_log_.is_open()) diag_log::fatal("could not open " + exchange_hold_path_ + " for writing");
			const int32_t fields[5] = { MAGIC_EXCHANGE_HOLD, diag_log::FORMAT_VERSION, diag_log::VALUE_WIDTH,
			                            static_cast<int32_t>(exchange_num_nodes),
			                            static_cast<int32_t>(driven_active() ? driven.n() : 0) };
			exchange_hold_log_.write(reinterpret_cast<const char*>(fields), sizeof(fields));
			exchange_hold_log_.write(reinterpret_cast<const char*>(global_cell_index_.data()),
			                         static_cast<std::streamsize>(sizeof(int32_t) * global_cell_index_.size()));
			exchange_hold_log_.flush();
			if (!exchange_hold_log_.good()) diag_log::fatal("could not write the header of " + exchange_hold_path_);
		}

		// The driven outfalls' stage file starts clean with the side-file it pairs with.
		if (driven_active())
		{
			write_driven_sidecar();
			outfall_stage_path_ = capture_dir_ + OUTFALL_STAGE_NAME;
			outfall_stage_log_.close();
			outfall_stage_log_.open(outfall_stage_path_, std::ios::binary | std::ios::trunc);
			if (!outfall_stage_log_.is_open()) diag_log::fatal("could not open " + outfall_stage_path_ + " for writing");
			diag_log::write_header(outfall_stage_log_, MAGIC_OUTFALL_STAGE, static_cast<int32_t>(driven.n()));
			outfall_stage_log_.flush();
			if (!outfall_stage_log_.good()) diag_log::fatal("could not write the header of " + outfall_stage_path_);
		}
	}


	// is_open() is only the not-initialised sentinel (no SWMM surface nodes); the
	// durability outcome is read through good(), because a stream can be open and
	// failed at once. A failure aborts rather than continuing: ofstream failure
	// latches, so every later checkpoint would sit over a dead series. The flush
	// runs before the checkpoint's cfg is written (triton.h), so an abort there
	// leaves the previous checkpoint resumable. MPI_Abort, not exit(): both
	// callers are rank-0-only.
	void swmm_triton::log_exchange_step(value_t dt, const value_t* gq)
	{
		if (rank_ != 0) return;
		if (!exchange_log.is_open()) return;   // no SWMM surface nodes / not initialized
		exchange_log.write(reinterpret_cast<const char*>(&dt), sizeof(value_t));
		exchange_log.write(reinterpret_cast<const char*>(gq), sizeof(value_t) * exchange_num_nodes);
		if (!exchange_log.good())
		{
			std::cerr << ERROR "Could not append to the SWMM exchange-replay side-file "
			          << exchange_log_path << ".\n"
			          << "         Aborting at this step rather than continuing. The "
			             "stream's failure state latches, so continuing would write "
			             "every later checkpoint over a dead series and make each one "
			             "a resume point whose replay cannot reach it. The latest "
			             "complete checkpoint remains resumable."
			          << std::endl;
			MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
		}
	}


	void swmm_triton::flush_exchange_log()
	{
		if (rank_ != 0) return;
		if (!exchange_log.is_open()) return;   // no SWMM surface nodes / not initialized
		exchange_log.flush();
		if (!exchange_log.good())
		{
			std::cerr << ERROR "Could not flush the SWMM exchange-replay side-file "
			          << exchange_log_path << " at a checkpoint write.\n"
			          << "         Aborting before this checkpoint's cfg is written, so "
			             "the resume picker returns the previous checkpoint, whose "
			             "series is covered and whose snapshot is complete."
			          << std::endl;
			MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
		}
		// The driven outfalls' stage file is flushed with the side-file it pairs with, ahead
		// of the same checkpoint cfg.
		if (outfall_stage_log_.is_open())
		{
			outfall_stage_log_.flush();
			if (!outfall_stage_log_.good())
			{
				std::cerr << ERROR "Could not flush " << outfall_stage_path_ << " at a checkpoint write.\n"
				          << "         Aborting before this checkpoint's cfg is written, so "
				             "the resume picker returns the previous checkpoint, whose "
				             "records are all on disk."
				          << std::endl;
				MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}
		}
		if (exchange_hold_log_.is_open())
		{
			exchange_hold_log_.flush();
			if (!exchange_hold_log_.good())
			{
				std::cerr << ERROR "Could not flush " << exchange_hold_path_ << " at a checkpoint write." << std::endl;
				MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
			}
		}
	}


	void swmm_triton::close_exchange_log()
	{
		if (rank_ != 0) return;
		if (exchange_log.is_open()) { exchange_log.flush(); exchange_log.close(); }
		if (outfall_stage_log_.is_open()) { outfall_stage_log_.flush(); outfall_stage_log_.close(); }
		if (exchange_hold_log_.is_open()) { exchange_hold_log_.flush(); exchange_hold_log_.close(); }
	}


	void swmm_triton::prepare_exchange_hold()
	{
		exchange_hold_active = true;
		hold_cap.assign(num_of_swmm_links, 0.0);
		new_depth_cap.assign(num_of_swmm_links, 0.0);
		scale_cap.assign(num_of_swmm_links, 0.0);
		if (rank_ != 0) return;
		const std::size_t n = (std::size_t)global_num_of_swmm_links;
		aux_global_hold_cap.assign(n, 0.0);
		aux_global_new_depth_cap.assign(n, 0.0);
		aux_global_scale_cap.assign(n, 0.0);
		global_hold_cap.assign(n, 0.0);
		global_new_depth_cap.assign(n, 0.0);
		global_scale_cap.assign(n, 0.0);
		exchange_hold_path_ = exchange_log_path.substr(0, exchange_log_path.find_last_of('/') + 1) + EXCHANGE_HOLD_NAME;
	}


	void swmm_triton::log_exchange_hold(double simtime_end, double dt)
	{
		if (rank_ != 0 || !exchange_hold_log_.is_open()) return;
		local_to_global(aux_global_hold_cap.data(), global_hold_cap.data(), node_to_rank_dict);
		local_to_global(aux_global_new_depth_cap.data(), global_new_depth_cap.data(), node_to_rank_dict);
		local_to_global(aux_global_scale_cap.data(), global_scale_cap.data(), node_to_rank_dict);
		const int n = exchange_num_nodes;
		const int m = driven_active() ? driven.n() : 0;
		std::vector<double> rec(2 + 3 * (std::size_t)n + (std::size_t)m);
		rec[0] = simtime_end;
		rec[1] = dt;
		for (int k = 0; k < n; ++k)
		{
			rec[2 + k] = static_cast<double>(global_hold_cap[k]);
			rec[2 + n + k] = static_cast<double>(global_new_depth_cap[k]);
			rec[2 + 2 * n + k] = static_cast<double>(global_scale_cap[k]);
		}
		// driven.hold_m is the depth each outfall's stage was read from this step, set by
		// set_driven_stages before the swmm_step this record pairs with.
		for (int i = 0; i < m; ++i) rec[2 + 3 * (std::size_t)n + i] = driven.hold_m[i];
		exchange_hold_log_.write(reinterpret_cast<const char*>(rec.data()),
		                         static_cast<std::streamsize>(sizeof(double) * rec.size()));
		if (!exchange_hold_log_.good())
		{
			std::cerr << ERROR "Could not append to " << exchange_hold_path_ << "." << std::endl;
			MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
		}
	}


	// ---------------------------------------------------------------------------
	// T1 capture of the SWMM step (rank 0). The writer only reads: it calls the
	// swmm_get* getters after swmm_step returned, formats what they returned with the
	// encoders above and appends it to its own files, so it cannot change SWMM's or
	// TRITON's state. The call sites are in triton.h (the per-step row after
	// st.stop(SWMM_TIME) and the print-instant row), both under DIAG_TIME.
	// ---------------------------------------------------------------------------

	/// Writes `content` to `path`, replacing the file; aborts the job on failure.
	static inline void write_diag_sidecar(const std::string& path, const std::string& content)
	{
		std::ofstream f(path, std::ios::binary | std::ios::trunc);
		if (!f.is_open()) diag_log::fatal("could not open " + path + " for writing");
		f.write(content.data(), (std::streamsize)content.size());
		f.flush();
		if (!f.good()) diag_log::fatal("could not write " + path);
	}

	/// The engine's names of every object of one type in index order, `skip_outfalls`
	/// leaving out outfall nodes (the numbering of the non-outfall ordinals).
	static inline std::vector<std::string> swmm_object_names(int obj_type, bool skip_outfalls)
	{
		std::vector<std::string> names;
		const int total = swmm_getCount(obj_type);
		char buf[1024];
		for (int i = 0; i < total; ++i)
		{
			if (skip_outfalls && (int)swmm_getValue(swmm_NODE_TYPE, i) == swmm_OUTFALL) continue;
			buf[0] = '\0';
			swmm_getName(obj_type, i, buf, (int)sizeof(buf));
			names.emplace_back(buf);
		}
		return names;
	}

	void swmm_triton::declare_step_diag(bool steps, bool node_path3_per_step, const std::string& links_key)
	{
		if (rank_ != 0) return;
		const bool want_links = !links_key.empty();
		if (!steps && !node_path3_per_step && !want_links) return;

		const int n = swmm_getNonOutfallNodeCount();
		sd_n_nodes_ = n;
		sd_path3_.assign((std::size_t)n, 0.0);
		sd_nonconv_.assign((std::size_t)(n > 0 ? n : 1), 0);

		if (steps || node_path3_per_step)
		{
			// The node sidecar is written on every process start, clean or resumed: its
			// bytes are a function of the model alone, so a resume leaves them equal.
			const std::vector<std::string> names = swmm_object_names(swmm_NODE, true);
			if ((int)names.size() != n)
				diag_log::fatal("the SWMM model lists " + std::to_string(names.size())
				                + " non-outfall nodes but the capture getter counts " + std::to_string(n));
			write_diag_sidecar(capture_dir_ + "swmm_node_diag.nodes", format_name_list(names));
		}

		if (steps)
		{
			if (coupled_substep != 0)
				cf_step_.declare_binary(capture_dir_ + "swmm_step_diag.bin", diag_log::MAGIC_SWMM_STEP_DIAG_V2, 0,
				                        diag_log::counted_block_record_reader(STEP_DIAG_V2_FIXED_BYTES, STEP_DIAG_COUNT_OFFSET,
				                                                              STEP_DIAG_ITEM_BYTES));
			else
				cf_step_.declare_binary(capture_dir_ + "swmm_step_diag.bin", diag_log::MAGIC_SWMM_STEP_DIAG, 0,
				                        diag_log::counted_block_record_reader(STEP_DIAG_FIXED_BYTES, STEP_DIAG_COUNT_OFFSET,
				                                                              STEP_DIAG_ITEM_BYTES));
			diag_files.push_back(&cf_step_);
			cf_node_path3_.declare_binary(capture_dir_ + "swmm_node_path3.bin", diag_log::MAGIC_SWMM_NODE_PATH3, n,
			                              diag_log::fixed_record_reader(node_path3_record_bytes(n)));
			diag_files.push_back(&cf_node_path3_);
			sd_interval_.reset(n);
			sd_a_ = true;
			sd_b_ = true;
		}

		if (node_path3_per_step)
		{
			cf_node_path3_step_.declare_binary(capture_dir_ + "swmm_node_path3_step.bin",
			                                   diag_log::MAGIC_SWMM_NODE_PATH3_STEP, n,
			                                   diag_log::fixed_record_reader(node_path3_step_record_bytes(n)));
			diag_files.push_back(&cf_node_path3_step_);
			sd_c_ = true;
		}

		if (want_links)
		{
			std::vector<std::string> listed;
			if (links_key != "ALL")
			{
				// A path, as swmm_coupling_nodes is: one link name per line.
				std::ifstream in(links_key);
				if (!in.is_open()) diag_log::fatal("could not open the swmm_diag_links list " + links_key);
				std::vector<int> lines;
				read_coupling_list(in, listed, lines);
			}
			std::vector<int> idx;
			std::string err;
			const std::vector<std::string> picked =
				select_diag_links(links_key, listed, swmm_object_names(swmm_LINK, false), idx, err);
			if (!err.empty()) diag_log::fatal(err);
			sd_flow_per_cfs_ = swmm_flow_units_per_cfs((int)swmm_getValue(swmm_FLOWUNITS, 0));
			if (!(sd_flow_per_cfs_ > 0.0)) diag_log::fatal("the SWMM model's flow units are not one T1d can convert to cfs");
			sd_link_idx_ = idx;
			sd_link_flow_.assign(idx.size(), 0.0);
			write_diag_sidecar(capture_dir_ + "swmm_link_flow_diag.links", format_name_list(picked));
			cf_link_flow_.declare_binary(capture_dir_ + "swmm_link_flow_diag.bin", diag_log::MAGIC_SWMM_LINK_FLOW,
			                             (int32_t)idx.size(),
			                             diag_log::fixed_record_reader(link_flow_record_bytes((int)idx.size())));
			diag_files.push_back(&cf_link_flow_);
			sd_d_ = true;
		}

		step_diag_active_ = true;
	}

	void swmm_triton::capture_step_diag(double step_end_time, double swmm_dt)
	{
		if (rank_ != 0 || !step_diag_due()) return;

		// The getters read the solution of the swmm_step that just returned and are
		// valid only on a step in which SWMM actually stepped; a step it did not
		// advance would read zeros by design, which step_diag_due() keeps out.
		int32_t trials = 0, n_nc = 0;
		double p3_pos = 0.0, p3_neg = 0.0, link_volume = 0.0;
		int got_nc = 0;
		if (sd_a_)
		{
			int t = 0, nn = 0;
			if (swmm_getStepDiagnostics(&t, &nn, &p3_pos, &p3_neg, &link_volume) == 2)
				diag_log::fatal("swmm_getStepDiagnostics refused its arguments");
			trials = t; n_nc = nn;
			const int g = swmm_getNonConvergedNodes(sd_nonconv_.data(), (int)sd_nonconv_.size());
			got_nc = g < 0 ? 0 : g;
			if (got_nc != n_nc)
				diag_log::fatal("the SWMM step reports " + std::to_string(n_nc) + " non-converged nodes but lists "
				                + std::to_string(got_nc));
		}
		int32_t n_sub = 0, n_nc_sub = 0;
		double swmm_clock = 0.0;
		if (sd_a_ && coupled_substep != 0)
		{
			int ns = 0, nns = 0;
			if (swmm_getSubstepDiagnostics(&ns, &nns, &swmm_clock) == 2)
				diag_log::fatal("swmm_getSubstepDiagnostics refused its arguments");
			n_sub = ns; n_nc_sub = nns;
		}
		if ((sd_b_ || sd_c_) && sd_n_nodes_ > 0)
		{
			const int w = swmm_getNodeStepDiagnostics(sd_path3_.data(), sd_n_nodes_);
			if (w < 0) std::fill(sd_path3_.begin(), sd_path3_.end(), 0.0);   // no dynamic wave solution: zero by contract
			else if (w != sd_n_nodes_)
				diag_log::fatal("swmm_getNodeStepDiagnostics wrote " + std::to_string(w) + " of "
				                + std::to_string(sd_n_nodes_) + " nodes");
		}

		if (sd_a_)
		{
			const std::vector<char> rec = coupled_substep != 0
				? encode_step_diag_record_v2(step_end_time, swmm_dt, trials, n_nc, p3_pos, p3_neg, link_volume,
				                             n_sub, n_nc_sub, swmm_clock, sd_nonconv_.data())
				: encode_step_diag_record(step_end_time, swmm_dt, trials, n_nc, p3_pos, p3_neg,
				                          link_volume, sd_nonconv_.data());
			cf_step_.append(rec.data(), rec.size());
		}
		if (sd_b_ && !sd_interval_.add_step(sd_path3_.data(), sd_nonconv_.data(), got_nc))
			diag_log::fatal("a non-converged node ordinal lies outside the non-outfall node range");
		if (sd_c_)
		{
			const std::vector<char> rec = encode_node_path3_step_record(step_end_time, swmm_dt, sd_path3_.data(), sd_n_nodes_);
			cf_node_path3_step_.append(rec.data(), rec.size());
		}
		if (sd_d_)
		{
			for (std::size_t k = 0; k < sd_link_idx_.size(); ++k)
				sd_link_flow_[k] = swmm_getValue(swmm_LINK_FLOW, sd_link_idx_[k]) / sd_flow_per_cfs_;
			const std::vector<char> rec = encode_link_flow_record(step_end_time, sd_link_flow_.data(), (int)sd_link_idx_.size());
			cf_link_flow_.append(rec.data(), rec.size());
		}
		if (sdd_nodes_)
		{
			const int w = swmm_getSubstepNodeP3(sdd_buf_.data(), (int)sdd_buf_.size());
			if (w < 0) std::fill(sdd_buf_.begin(), sdd_buf_.end(), 0.0);   // no dynamic wave solution: zero by contract
			else if ((std::size_t)w * 3 != sdd_buf_.size())
				diag_log::fatal("swmm_getSubstepNodeP3 wrote " + std::to_string(w) + " of "
				                + std::to_string(sdd_buf_.size() / 3) + " nodes");
			for (std::size_t k = 0; k < sdd_node_ordinals_.size(); ++k)
				for (int b = 0; b < 3; ++b)
					sdd_row_[3 * k + b] = sdd_buf_[3 * (std::size_t)sdd_node_ordinals_[k] + b];
			const std::vector<char> rec = encode_substep_node_p3_record(step_end_time, sdd_row_.data(), (int)sdd_node_ordinals_.size());
			cf_substep_node_p3_.append(rec.data(), rec.size());
		}
		capture_node_volume_step();
		capture_node_trace_step();
		capture_conduit_attribution_step();
		capture_conduit_momentum_step();
	}

	void swmm_triton::declare_substep_diag(bool on, const std::string& nodes_key)
	{
		if (rank_ != 0 || !on) return;
		const int n_driven = driven_active() ? driven.n() : 0;
		cf_substep_.declare_binary(capture_dir_ + "swmm_substep_diag.bin", diag_log::MAGIC_SWMM_SUBSTEP_DIAG, n_driven,
		                           diag_log::fixed_record_reader(substep_diag_record_bytes(n_driven)));
		diag_files.push_back(&cf_substep_);
		sdd_vol_m3_.assign((std::size_t)n_driven, 0.0);

		if (!nodes_key.empty())
		{
			const std::vector<std::string> all = swmm_object_names(swmm_NODE, true);
			std::vector<std::string> listed;
			if (nodes_key == "ALL")
				listed = all;
			else
			{
				// A path, as swmm_coupling_nodes is: one node name per line.
				std::ifstream in(nodes_key);
				if (!in.is_open()) diag_log::fatal("could not open the swmm_diag_substep_nodes list " + nodes_key);
				std::vector<int> lines;
				read_coupling_list(in, listed, lines);
				if (listed.empty()) diag_log::fatal("the swmm_diag_substep_nodes list names no node");
				const std::pair<int, int> rep = find_repeated_name(listed);
				if (rep.first >= 0)
					diag_log::fatal("swmm_diag_substep_nodes names \"" + listed[rep.second] + "\" twice");
			}
			sdd_node_ordinals_.clear();
			std::vector<std::string> picked;
			for (const std::string& name : listed)
			{
				int found = -1;
				for (std::size_t j = 0; j < all.size(); ++j)
					if (swmm_upper(all[j]) == swmm_upper(name)) { found = (int)j; break; }
				if (found < 0)
					diag_log::fatal("swmm_diag_substep_nodes names \"" + name + "\", which is not a non-outfall node of the SWMM model");
				sdd_node_ordinals_.push_back(found);
				picked.push_back(all[(std::size_t)found]);
			}
			write_diag_sidecar(capture_dir_ + "swmm_substep_node_p3.nodes", format_name_list(picked));
			cf_substep_node_p3_.declare_binary(capture_dir_ + "swmm_substep_node_p3.bin", diag_log::MAGIC_SWMM_SUBSTEP_NODE_P3,
			                                   (int32_t)picked.size(),
			                                   diag_log::fixed_record_reader(substep_node_p3_record_bytes((int)picked.size())));
			diag_files.push_back(&cf_substep_node_p3_);
			sdd_buf_.assign(3 * all.size(), 0.0);
			sdd_row_.assign(3 * picked.size(), 0.0);
			sdd_nodes_ = true;
			substep_diag_active_ = true;
		}

		if (swmm_setSubstepCapture(1) != 0) diag_log::fatal("swmm_setSubstepCapture refused its argument");
		if (swmm_setSubstepCallback(&swmm_triton::substep_callback, this) != 0)
			diag_log::fatal("swmm_setSubstepCallback refused its arguments");
	}

	void swmm_triton::on_substep(double clock_s, double h_s, int trials, int n_nonconv, double p3_pos, double p3_neg,
	                             int n_surcharged, int n_pond_clamped, const double* tracked_vol, int n_tracked)
	{
		// Closed while a resume replays its prefix through swmm_step: those sub-steps are
		// already in the kept records, which open_resume positions after the replay.
		if (rank_ != 0 || !cf_substep_.is_open()) return;
		const int n_driven = driven_active() ? driven.n() : 0;
		if (n_tracked != n_driven)
			diag_log::fatal("the engine tracked " + std::to_string(n_tracked) + " links but " + std::to_string(n_driven)
			                + " driven outfalls are listed");
		for (int i = 0; i < n_driven; ++i)
			sdd_vol_m3_[(std::size_t)i] = driven.link_sign[i] * tracked_vol[i] * driven.flow_m3s_per_unit;
		const std::vector<char> rec = encode_substep_diag_record(clock_s, h_s, trials, n_nonconv, p3_pos, p3_neg,
		                                                         n_surcharged, n_pond_clamped, sdd_vol_m3_.data(), n_driven);
		cf_substep_.append(rec.data(), rec.size());
	}

	void swmm_triton::write_node_path3_interval(double t_end, bool only_if_pending)
	{
		if (rank_ != 0 || !sd_b_) return;
		if (only_if_pending && sd_interval_.steps == 0) return;
		const std::vector<char> rec = sd_interval_.take(t_end);
		cf_node_path3_.append(rec.data(), rec.size());
	}

	void swmm_triton::declare_node_volume(bool on)
	{
		if (rank_ != 0 || !on) return;
		const int n = swmm_getNonOutfallNodeCount();
		if (n <= 0)
			diag_log::fatal("swmm_diag_node_volume=1 but the SWMM model lists no non-outfall node to capture");
		// The node list beside the bin, written on every process start like swmm_node_diag.nodes:
		// its bytes are a function of the model alone, so a resume leaves them equal.
		const std::vector<std::string> names = swmm_object_names(swmm_NODE, true);
		if ((int)names.size() != n)
			diag_log::fatal("the SWMM model lists " + std::to_string(names.size())
			                + " non-outfall nodes but the capture getter counts " + std::to_string(n));
		write_diag_sidecar(capture_dir_ + "swmm_node_volume.nodes", format_name_list(names));
		sd_vol_interval_.agreement = coupled_test_ponded_relaxed != 0 || coupled_test_ponded_implicit != 0;
		const bool v3 = sd_vol_interval_.agreement;
		const bool v4 = coupled_node_volume_exact != 0;   // never with v3: refused together
		sd_vol_interval_.carried = v4;
		cf_node_volume_.declare_binary(capture_dir_ + "swmm_node_volume.bin",
		                               v4 ? MAGIC_SWMM_NODE_VOLUME_V4
		                               : v3 ? diag_log::MAGIC_SWMM_NODE_VOLUME_V3 : diag_log::MAGIC_SWMM_NODE_VOLUME, n,
		                               diag_log::fixed_record_reader(node_volume_record_bytes(n)
		                                                             + (v3 ? 12 * (std::size_t)n : 0)
		                                                             + (v4 ? 16 * (std::size_t)n : 0)));
		sd_vol_carry_.assign(2 * (std::size_t)n, 0.0);
		diag_files.push_back(&cf_node_volume_);
		sd_vol_buf_.assign(5 * (std::size_t)n, 0.0);
		sd_vol_terms_.assign(6 * (std::size_t)n, 0.0);
		sd_vol_branch_.assign(3 * (std::size_t)n, 0);
		sd_vol_agree_max_.assign((std::size_t)n, 0.0);
		sd_vol_agree_over_.assign((std::size_t)n, 0);
		sd_vol_interval_.reset(n);
		sd_vol_ = true;
		if (swmm_setNodeVolumeCapture(1) != 0) diag_log::fatal("swmm_setNodeVolumeCapture refused its argument");
	}

	void swmm_triton::capture_node_volume_step()
	{
		if (rank_ != 0 || !sd_vol_) return;
		const int n = sd_vol_interval_.n;
		const int w = swmm_getNodeVolumeStep(sd_vol_buf_.data(), (int)sd_vol_buf_.size());
		if (w < 0) std::fill(sd_vol_buf_.begin(), sd_vol_buf_.end(), 0.0);   // no dynamic wave solution: zero by contract
		else if (w != n)
			diag_log::fatal("swmm_getNodeVolumeStep wrote " + std::to_string(w) + " of " + std::to_string(n) + " nodes");
		const int c = swmm_getNodeVolumeBranches(sd_vol_branch_.data(), (int)sd_vol_branch_.size());
		if (c < 0) std::fill(sd_vol_branch_.begin(), sd_vol_branch_.end(), 0);
		else if (c != n)
			diag_log::fatal("swmm_getNodeVolumeBranches wrote " + std::to_string(c) + " of " + std::to_string(n) + " nodes");
		const int tw = swmm_getNodeVolumeTerms(sd_vol_terms_.data(), (int)sd_vol_terms_.size());
		if (tw < 0) std::fill(sd_vol_terms_.begin(), sd_vol_terms_.end(), 0.0);
		else if (tw != n)
			diag_log::fatal("swmm_getNodeVolumeTerms wrote " + std::to_string(tw) + " of " + std::to_string(n) + " nodes");
		sd_vol_interval_.add_step(sd_vol_buf_.data(), sd_vol_terms_.data(), sd_vol_branch_.data());
		if (sd_vol_interval_.agreement)
		{
			const int aw = swmm_getNodeVolumeAgreement(sd_vol_agree_max_.data(), sd_vol_agree_over_.data(), n);
			if (aw < 0)   // no dynamic wave solution: zero by contract
			{
				std::fill(sd_vol_agree_max_.begin(), sd_vol_agree_max_.end(), 0.0);
				std::fill(sd_vol_agree_over_.begin(), sd_vol_agree_over_.end(), 0);
			}
			else if (aw != n)
				diag_log::fatal("swmm_getNodeVolumeAgreement wrote " + std::to_string(aw) + " of " + std::to_string(n) + " nodes");
			sd_vol_interval_.add_agreement(sd_vol_agree_max_.data(), sd_vol_agree_over_.data());
		}
		if (sd_vol_interval_.carried)
		{
			const int cw = swmm_getNodeCarry(sd_vol_carry_.data(), (int)sd_vol_carry_.size());
			if (cw != n)
				diag_log::fatal("swmm_getNodeCarry wrote " + std::to_string(cw) + " of " + std::to_string(n) + " nodes");
			sd_vol_interval_.add_carry(sd_vol_carry_.data());
		}
	}

	void swmm_triton::write_node_volume_interval(double t_end, bool only_if_pending)
	{
		if (rank_ != 0 || !sd_vol_) return;
		if (only_if_pending && sd_vol_interval_.steps == 0) return;
		const std::vector<char> rec = sd_vol_interval_.take(t_end);
		cf_node_volume_.append(rec.data(), rec.size());
	}

	void swmm_triton::declare_node_trace(const std::string& nodes_key)
	{
		if (rank_ != 0 || nodes_key.empty()) return;
		std::ifstream in(nodes_key);
		if (!in.is_open()) diag_log::fatal("could not open the swmm_diag_node_trace list " + nodes_key);
		std::vector<std::string> listed;
		std::vector<int> lines;
		read_coupling_list(in, listed, lines);
		if (listed.empty()) diag_log::fatal("the swmm_diag_node_trace list names no node");
		const std::pair<int, int> rep = find_repeated_name(listed);
		if (rep.first >= 0)
			diag_log::fatal("swmm_diag_node_trace names \"" + listed[rep.second] + "\" twice");
		const std::vector<std::string> all = swmm_object_names(swmm_NODE, false);
		std::vector<int> index;
		std::vector<std::string> picked;
		for (const std::string& name : listed)
		{
			int found = -1;
			for (std::size_t j = 0; j < all.size(); ++j)
				if (swmm_upper(all[j]) == swmm_upper(name)) { found = (int)j; break; }
			if (found < 0 || (int)swmm_getValue(swmm_NODE_TYPE, found) == swmm_OUTFALL)
				diag_log::fatal("swmm_diag_node_trace names \"" + name + "\", which is not a non-outfall node of the SWMM model");
			index.push_back(found);
			picked.push_back(all[(std::size_t)found]);
		}
		// The names beside the bin, written on every process start: their bytes are a function of
		// the list and the model, so a resume leaves them equal.
		write_diag_sidecar(capture_dir_ + "swmm_node_trace.nodes", format_name_list(picked));
		sd_trace_n_ = (int)picked.size();
		cf_node_trace_.declare_binary(capture_dir_ + "swmm_node_trace.bin", diag_log::MAGIC_SWMM_NODE_TRACE, sd_trace_n_,
		                              diag_log::fixed_record_reader(node_trace_record_bytes(sd_trace_n_)));
		diag_files.push_back(&cf_node_trace_);
		sd_trace_ = true;
		if (swmm_setNodeTrace(index.data(), sd_trace_n_) != 0) diag_log::fatal("swmm_setNodeTrace refused its list");
	}

	void swmm_triton::capture_node_trace_step()
	{
		if (rank_ != 0 || !sd_trace_) return;
		const int steps = swmm_getNodeTraceSteps();
		if (steps < 0) diag_log::fatal("swmm_getNodeTraceSteps reports no trace configured");
		if (steps == 0) return;   // no dynamic wave solution in this step: no record
		const std::size_t stride = SWMM_NODE_TRACE_HEADER_VALUES + (std::size_t)sd_trace_n_ * SWMM_NODE_TRACE_NODE_VALUES;
		sd_trace_buf_.resize((std::size_t)steps * stride);
		const int w = swmm_getNodeTrace(sd_trace_buf_.data(), (int)sd_trace_buf_.size());
		if (w != steps)
			diag_log::fatal("swmm_getNodeTrace wrote " + std::to_string(w) + " of " + std::to_string(steps) + " routing steps");
		for (int s = 0; s < steps; ++s)
		{
			const std::vector<char> rec = encode_node_trace_record(sd_trace_buf_.data() + (std::size_t)s * stride, sd_trace_n_);
			cf_node_trace_.append(rec.data(), rec.size());
		}
	}

	void swmm_triton::declare_conduit_attribution(bool on)
	{
		if (rank_ != 0 || !on) return;
		if (swmm_setConduitAttribution(1) != 0) diag_log::fatal("swmm_setConduitAttribution refused its argument");
		const int m = swmm_getConduitCount();
		if (m <= 0)
			diag_log::fatal("swmm_diag_conduit_attribution=1 but the SWMM model lists no conduit to capture");
		std::vector<int> link_index((std::size_t)m);
		if (swmm_getConduitLinks(link_index.data(), m) != m)
			diag_log::fatal("swmm_getConduitLinks did not write " + std::to_string(m) + " conduits");
		std::vector<std::string> names;
		char buf[1024];
		for (const int li : link_index)
		{
			buf[0] = '\0';
			swmm_getName(swmm_LINK, li, buf, (int)sizeof(buf));
			names.emplace_back(buf);
		}
		write_diag_sidecar(capture_dir_ + "swmm_conduit_attribution.links", format_name_list(names));
		cf_conduit_attr_.declare_binary(capture_dir_ + "swmm_conduit_attribution.bin", diag_log::MAGIC_SWMM_CONDUIT_ATTRIBUTION, m,
		                                diag_log::fixed_record_reader(conduit_attribution_record_bytes(m)));
		diag_files.push_back(&cf_conduit_attr_);
		sd_ca_snap_.assign(3 * (std::size_t)m, 0.0);
		sd_ca_att_.assign(3 * (std::size_t)m, 0.0);
		sd_ca_interval_.reset(m);
		sd_ca_ = true;
	}

	void swmm_triton::seed_conduit_attribution()
	{
		if (rank_ != 0 || !sd_ca_) return;
		const int m = sd_ca_interval_.m;
		if (swmm_getConduitSnapshot(sd_ca_snap_.data(), (int)sd_ca_snap_.size()) != m)
			diag_log::fatal("swmm_getConduitSnapshot did not write " + std::to_string(m) + " conduits");
		for (std::size_t k = 0; k < (std::size_t)m; ++k)
		{
			sd_ca_interval_.prev_v[k] = sd_ca_snap_[3 * k];
			sd_ca_interval_.prev_h1[k] = sd_ca_snap_[3 * k + 1];
			sd_ca_interval_.prev_h2[k] = sd_ca_snap_[3 * k + 2];
		}
		sd_ca_interval_.have_prev = true;
	}

	void swmm_triton::declare_conduit_momentum(bool on)
	{
		if (rank_ != 0 || !on) return;
		if (swmm_setConduitMomentum(1) != 0) diag_log::fatal("swmm_setConduitMomentum refused its argument");
		const int total = swmm_getCount(swmm_LINK);
		std::vector<int> link_index((std::size_t)(total > 0 ? total : 1));
		const int m = swmm_getConduitMomentumLinks(link_index.data(), (int)link_index.size());
		if (m <= 0)
			diag_log::fatal("swmm_diag_conduit_momentum=1 but the SWMM model lists no conduit to capture");
		std::vector<std::string> names;
		char buf[1024];
		for (int c = 0; c < m; ++c)
		{
			buf[0] = '\0';
			swmm_getName(swmm_LINK, link_index[(std::size_t)c], buf, (int)sizeof(buf));
			names.emplace_back(buf);
		}
		write_diag_sidecar(capture_dir_ + "swmm_conduit_momentum.links", format_name_list(names));
		cf_conduit_momentum_.declare_binary(capture_dir_ + "swmm_conduit_momentum.bin", MAGIC_SWMM_CONDUIT_MOMENTUM, m,
		                                    diag_log::fixed_record_reader(conduit_momentum_record_bytes(m)));
		diag_files.push_back(&cf_conduit_momentum_);
		sd_cm_buf_.assign(6 * (std::size_t)m, 0.0);
		sd_cm_interval_.reset(m);
		sd_cm_ = true;
	}

	void swmm_triton::capture_conduit_momentum_step()
	{
		if (rank_ != 0 || !sd_cm_) return;
		const int w = swmm_getConduitMomentum(sd_cm_buf_.data(), (int)sd_cm_buf_.size());
		if (w == 0) return;   // no dynamic wave solution in this step
		if (w != sd_cm_interval_.m)
			diag_log::fatal("swmm_getConduitMomentum wrote " + std::to_string(w) + " of "
			                + std::to_string(sd_cm_interval_.m) + " conduits");
		sd_cm_interval_.add_step(sd_cm_buf_.data());
	}

	void swmm_triton::write_conduit_momentum_interval(double t_end, bool only_if_pending)
	{
		if (rank_ != 0 || !sd_cm_) return;
		if (only_if_pending && sd_cm_interval_.n_steps == 0) return;
		const std::vector<char> rec = sd_cm_interval_.take(t_end);
		cf_conduit_momentum_.append(rec.data(), rec.size());
	}

	void swmm_triton::capture_conduit_attribution_step()
	{
		if (rank_ != 0 || !sd_ca_) return;
		const int m = sd_ca_interval_.m;
		const int s = swmm_getConduitSnapshot(sd_ca_snap_.data(), (int)sd_ca_snap_.size());
		if (s >= 0 && s != m)
			diag_log::fatal("swmm_getConduitSnapshot wrote " + std::to_string(s) + " of " + std::to_string(m) + " conduits");
		const int w = swmm_getConduitAttribution(sd_ca_att_.data(), (int)sd_ca_att_.size());
		if (w < 0) std::fill(sd_ca_att_.begin(), sd_ca_att_.end(), 0.0);   // no dynamic wave solution: zero by contract
		else if (w != m)
			diag_log::fatal("swmm_getConduitAttribution wrote " + std::to_string(w) + " of " + std::to_string(m) + " conduits");
		const int r = swmm_getConduitSteps();
		sd_ca_interval_.add_step(s >= 0 ? sd_ca_snap_.data() : nullptr, sd_ca_att_.data(), r > 0 ? r : 0);
	}

	void swmm_triton::write_conduit_attribution_interval(double t_end, bool only_if_pending)
	{
		if (rank_ != 0 || !sd_ca_) return;
		if (only_if_pending && sd_ca_interval_.steps == 0) return;
		const std::vector<char> rec = sd_ca_interval_.take(t_end);
		cf_conduit_attr_.append(rec.data(), rec.size());
	}


	// ---------------------------------------------------------------------------
	// Driven-stage open-water outfalls (cfg swmm_driven_outfalls). See the block
	// of pure functions above the class for what the feature does. Only the
	// pieces that read the list, place its cells, ask the engine, and write the
	// capture file live here; each does nothing with the key absent.
	// ---------------------------------------------------------------------------

	void swmm_triton::read_driven_outfalls(const std::string& inp_filename, const inp_coupled_list_t& parsed)
	{
		std::ifstream list_file(driven.key.c_str());
		if (!list_file.is_open()) {
			std::cerr << ERROR "Cannot read the driven-outfall list " << driven.key
			          << " (swmm_driven_outfalls)." << std::endl;
			exit(EXIT_FAILURE);
		}
		driven.names.clear();
		driven.lines.clear();
		read_coupling_list(list_file, driven.names, driven.lines);
		// A list that names nothing lists no outfall: no later statement of this block runs.
		if (driven.names.empty()) return;

		std::ifstream inp(inp_filename.c_str());
		std::vector<std::string> outfall_names, outfall_types;
		read_inp_outfall_types(inp, outfall_names, outfall_types);
		const driven_outfall_error_t err = check_driven_outfalls(driven.names, driven.lines, outfall_names,
		                                                         outfall_types, parsed.names, parsed.coord_names);
		if (!err.what.empty()) {
			std::cerr << ERROR "Driven-outfall list " << driven.key << " line " << err.line << ": "
			          << err.what << " (swmm_driven_outfalls)." << std::endl;
			exit(EXIT_FAILURE);
		}
		driven.size_state();
		if (rank_ == 0) {
			std::cerr << IN "SWMM driven outfalls: " << driven.n() << ", listed in " << driven.key << std::endl;
		}
	}


	void swmm_triton::process_driven_outfall_locations(const value_t xll, const value_t yll, const value_t dx,
	                                                   const int global_rows, const int global_cols,
	                                                   const MpiUtils::partition_data_t pd)
	{
		const int n = driven.n();
		driven.cell_row.assign(n, -1);
		driven.cell_col.assign(n, -1);
		driven.owner.assign(n, -1);
		driven.pos.assign(n, -1);

		std::vector<int> interior_rows;
		for (std::size_t r = 0; r < pd.part_dims.size(); ++r)
			interior_rows.push_back(pd.part_dims[r].first - 2 * GHOST_CELL_PADDING);

		// A node's [COORDINATES] entry: the first one wins, names compare as SWMM's do.
		auto locate = [&](const std::string& name, int& row, int& col) -> bool {
			for (std::size_t j = 0; j < nodeID_all.size(); ++j) {
				if (swmm_upper(nodeID_all[j]) == swmm_upper(name)) {
					col = calc_swmm_node_col(x_all[j], xll, dx);
					row = calc_swmm_node_row(y_all[j], yll, dx, global_rows);
					return true;
				}
			}
			return false;
		};

		bool refused = false;
		for (int i = 0; i < n; ++i) {
			int row = -1, col = -1;
			if (!locate(driven.names[i], row, col)) {
				std::cerr << ERROR "Driven outfall " << driven.names[i] << " has no [COORDINATES] entry." << std::endl;
				refused = true;
				continue;
			}
			int first_row = 0;
			const int owner = (col >= 0 && col < global_cols) ? strip_owner(row, interior_rows, first_row) : -1;
			if (owner < 0) {
				std::cerr << ERROR "Driven outfall " << driven.names[i] << " is out of bounds" << std::endl;
				refused = true;
				continue;
			}
			driven.cell_row[i] = row;
			driven.cell_col[i] = col;
			driven.owner[i] = owner;
			if (rank_ == owner)
				driven.pos[i] = (row - first_row + GHOST_CELL_PADDING) * (global_cols + 2 * GHOST_CELL_PADDING)
				                + (col + GHOST_CELL_PADDING);
		}

		// Two kernels would write one cell's depth: a coupling node's exchange kernel, or
		// another outfall's backflow kernel. Every rank evaluates the same names, so
		// every rank refuses together.
		for (int i = 0; i < n && !refused; ++i) {
			for (std::size_t k = 0; k < global_nodeID.size(); ++k) {
				int row = -1, col = -1;
				if (!locate(global_nodeID[k], row, col)) continue;
				if (row == driven.cell_row[i] && col == driven.cell_col[i]) {
					std::cerr << ERROR "Driven outfall " << driven.names[i] << " shares its cell with coupling node "
					          << global_nodeID[k] << "." << std::endl;
					refused = true;
					break;
				}
			}
			for (int j = 0; j < i && !refused; ++j) {
				if (driven.cell_row[j] == driven.cell_row[i] && driven.cell_col[j] == driven.cell_col[i]) {
					std::cerr << ERROR "Driven outfall " << driven.names[i] << " shares its cell with driven outfall "
					          << driven.names[j] << "." << std::endl;
					refused = true;
				}
			}
		}
		if (refused) exit(EXIT_FAILURE);
	}


	void swmm_triton::init_driven_outfalls_engine(const std::string& inp_filename, const bool us_units)
	{
		const int n = driven.n();
		driven.node_idx.assign(n, -1);
		driven.link_idx.assign(n, -1);
		driven.link_sign.assign(n, 0);
		driven.engine_names.assign(n, std::string());
		driven.us_units = us_units;
		driven.flow_m3s_per_unit = swmm_flow_units_m3s_per_unit(static_cast<int>(swmm_getValue(swmm_FLOWUNITS, 0)));

		std::ifstream inp(inp_filename.c_str());
		const inp_conduit_ends_t ends = read_inp_conduit_ends(inp);

		bool refused = false;
		if (!(driven.flow_m3s_per_unit > 0.0)) {
			std::cerr << ERROR "The SWMM model's flow units are not ones a driven outfall can convert to m3/s." << std::endl;
			refused = true;
		}
		const int n_links = swmm_getCount(swmm_LINK);
		char buf[1024];
		for (int i = 0; i < n && !refused; ++i) {
			const int idx = swmm_getIndex(swmm_NODE, driven.names[i].c_str());
			if (idx < 0) {
				std::cerr << ERROR "Driven outfall " << driven.names[i] << " is not a node of the SWMM model." << std::endl;
				refused = true;
				continue;
			}
			if (static_cast<int>(swmm_getValue(swmm_NODE_TYPE, idx)) != swmm_OUTFALL) {
				std::cerr << ERROR "Driven outfall " << driven.names[i] << " is not an OUTFALL node of the SWMM model." << std::endl;
				refused = true;
				continue;
			}
			driven.node_idx[i] = idx;
			buf[0] = '\0';
			swmm_getName(swmm_NODE, idx, buf, static_cast<int>(sizeof(buf)));
			driven.engine_names[i] = buf;
			driven.invert_m[i] = swmm_engine_length_m(swmm_getValue(swmm_NODE_ELEV, idx), us_units);

			// SWMM's outfall flow reads 0 when the node both receives and sends
			// (node_getSystemOutflow), so an outfall with more than one connected link has
			// no single link flow to read; with none there is nothing to read at all.
			int connected = 0, link = -1;
			for (int j = 0; j < n_links; ++j) {
				if (static_cast<int>(swmm_getValue(swmm_LINK_NODE1, j)) == idx
				    || static_cast<int>(swmm_getValue(swmm_LINK_NODE2, j)) == idx) {
					++connected;
					link = j;
				}
			}
			if (connected != 1) {
				std::cerr << ERROR "Driven outfall " << driven.names[i] << " has " << connected
				          << " connected links; a driven outfall needs exactly one." << std::endl;
				refused = true;
				continue;
			}
			driven.link_idx[i] = link;
			buf[0] = '\0';
			swmm_getName(swmm_LINK, link, buf, static_cast<int>(sizeof(buf)));
			int sign = driven_outfall_link_sign(ends, std::string(buf), driven.names[i]);
			if (sign == 2)   // not a conduit of the .inp (a pump, orifice, weir or outlet keeps its ends)
				sign = (static_cast<int>(swmm_getValue(swmm_LINK_NODE2, link)) == idx) ? 1 : -1;
			if (sign == 0) {
				std::cerr << ERROR "Driven outfall " << driven.names[i] << ": the .inp joins no end of its link "
				          << buf << " to it." << std::endl;
				refused = true;
				continue;
			}
			driven.link_sign[i] = sign;
		}
		if (refused) MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
		std::cerr << IN "SWMM driven outfalls checked against the engine: " << n << " outfall(s), one connected link each" << std::endl;
	}


	void swmm_triton::write_driven_sidecar()
	{
		if (rank_ != 0 || !driven_active()) return;
		write_diag_sidecar(capture_dir_ + OUTFALL_STAGE_NODES_NAME, format_name_list(driven.engine_names));
	}


	void swmm_triton::set_driven_stages(const double* stage_m, const double* hold_m)
	{
		if (rank_ != 0 || !driven_active()) return;
		for (int i = 0; i < driven.n(); ++i) {
			driven.stage_m[i] = stage_m[i];
			driven.hold_m[i] = hold_m[i];
			swmm_setValue(swmm_NODE_HEAD, driven.node_idx[i], driven_stage_to_model_units(stage_m[i], driven.us_units));
		}
	}


	void swmm_triton::log_driven_flows(double step_end_time, double swmm_dt, double triton_dt, double dx, double hextra)
	{
		if (rank_ != 0 || !driven_active()) return;
		const int n = driven.n();
		// swmm_substep=1: SWMM stepped each outfall's link once per sub-step inside this TRITON
		// step, so the exchange is the volume it moved over all of them, not the last sub-step's
		// rate times the whole step. With the option off the flow is read as it always was.
		if (coupled_substep != 0) {
			driven.tracked_vol.assign(static_cast<std::size_t>(n), 0.0);
			if (swmm_getTrackedLinkVolumes(driven.tracked_vol.data(), n) != 0)
				diag_log::fatal("swmm_getTrackedLinkVolumes refused its arguments");
		}
		for (int i = 0; i < n; ++i) {
			// The model's flow unit follows the .inp orientation of the link; link_sign makes
			// the flow positive INTO the outfall (discharge to the open water).
			const double q_model = coupled_substep != 0 ? driven.tracked_vol[i] / swmm_dt
			                                            : swmm_getValue(swmm_LINK_FLOW, driven.link_idx[i]);
			const double q_out = driven.link_sign[i] * q_model * driven.flow_m3s_per_unit;
			driven.q_out_m3s[i] = q_out;
			const double q_back = q_out < 0.0 ? -q_out : 0.0;
			driven.q_back_req[i] = q_back;
			double applied = 0.0;
			if (q_back > 0.0) {
				// What the cell can give, by the kernel's own function on the depth the stage
				// was read from (the exchange kernels never write this cell, so it is the
				// depth the backflow kernel will see).
				value_t hij = static_cast<value_t>(driven.hold_m[i]), qx = 0, qy = 0, ap = 0;
				driven_outfall_backflow_cell<value_t>(static_cast<value_t>(q_back), static_cast<value_t>(dx),
				                                      static_cast<value_t>(triton_dt), static_cast<value_t>(hextra),
				                                      hij, qx, qy, ap);
				applied = static_cast<double>(ap);
			}
			driven.q_back_applied_m3s[i] = applied;
		}
		const std::vector<char> rec = encode_outfall_stage_record(step_end_time, swmm_dt, driven.stage_m.data(),
		                                                          driven.q_out_m3s.data(),
		                                                          driven.q_back_applied_m3s.data(), n);
		if (!outfall_stage_log_.is_open()) return;
		outfall_stage_log_.write(rec.data(), static_cast<std::streamsize>(rec.size()));
		if (!outfall_stage_log_.good()) {
			std::cerr << ERROR "Could not append to " << outfall_stage_path_ << ".\n"
			          << "         Aborting at this step rather than continuing: the stream's failure state latches, "
			             "so every later checkpoint would sit over a file that stopped growing. The latest "
			             "complete checkpoint remains resumable." << std::endl;
			MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
		}
	}


	std::string swmm_triton::sweep_snapshot_markers()
	{
		return dispose_snapshot_artifacts(snapshot_keep_previous);
	}


	// Splits a snapshot-directory entry name into its checkpoint id and the
	// suffix after ".snapshot" when the name is exactly
	// "{prefix}{digits}.snapshot{suffix}" with a suffix this mechanism writes;
	// false for every other name, including a retained "*.prev{k}", which is how
	// a retained file stays invisible to both readers below.
	static bool parse_snapshot_entry_name(const std::string& name,
	                                      const std::string& prefix,
	                                      long* id_out, std::string* suffix_out)
	{
		if (name.rfind(prefix, 0) != 0) return false;
		const std::size_t digits_at = prefix.size();
		std::size_t i = digits_at;
		while (i < name.size() && name[i] >= '0' && name[i] <= '9') ++i;
		if (i == digits_at) return false;
		static const std::string kExt = ".snapshot";
		if (name.compare(i, kExt.size(), kExt) != 0) return false;
		const std::string suffix = name.substr(i + kExt.size());
		if (suffix != "" && suffix != ".part" && suffix != ".killed" && suffix != ".failed")
			return false;
		*id_out = std::stol(name.substr(digits_at, i - digits_at));
		*suffix_out = suffix;
		return true;
	}


	std::string swmm_triton::dispose_snapshot_artifacts(bool keep_previous)
	{
		if (rank_ != 0) return std::string();
		if (snapshot_path_stem.empty()) return std::string();   // snapshots disabled by cfg

		const std::filesystem::path stem(snapshot_path_stem);
		const std::filesystem::path dir = stem.parent_path();
		const std::string prefix = stem.filename().string() + "_cp";

		// Collect first, act second: renaming or removing entries under an open
		// directory_iterator leaves unspecified whether it sees the new names.
		std::vector<std::filesystem::path> published, markers;
		long max_prev = 0;
		{
			std::error_code ec;
			for (const auto& e : std::filesystem::directory_iterator(dir, ec))
			{
				if (ec) break;
				const std::string name = e.path().filename().string();

				// k scans every "*.prev{j}" in the directory, not only this
				// stem's, so the rename target cannot exist anywhere.
				const std::size_t p = name.rfind(".prev");
				if (p != std::string::npos && p + 5 < name.size() &&
				    name.find_first_not_of("0123456789", p + 5) == std::string::npos)
				{
					const long j = std::stol(name.substr(p + 5));
					if (j > max_prev) max_prev = j;
					continue;
				}

				long id = 0;
				std::string suffix;
				if (!parse_snapshot_entry_name(name, prefix, &id, &suffix)) continue;
				(suffix.empty() ? published : markers).push_back(e.path());
			}
		}
		const std::string prev_suffix = ".prev" + std::to_string(max_prev + 1);

		auto keep = [&](const std::filesystem::path& from, std::error_code& rec) {
			std::filesystem::rename(from, from.string() + prev_suffix, rec);
		};

		// Published names first: a survivor is the cross-run hazard, so it
		// stops the clean start.
		for (const auto& f : published)
		{
			std::error_code rec;
			if (keep_previous) keep(f, rec);
			else               std::filesystem::remove(f, rec);
			if (rec)
			{
				std::cerr << ERROR "Clean start refused: the earlier run's SWMM state "
				             "snapshot " << f.string() << " could not be "
				          << (keep_previous ? "renamed" : "removed")
				          << " (" << rec.message() << ").\n"
				          << "         Left in place, a later resume of this run at "
				             "that checkpoint could load the earlier run's SWMM state. "
				             "Remove or move it by hand, then start again."
				          << std::endl;
				return f.string();
			}
		}

		for (const auto& f : markers)
		{
			const bool is_failed = f.extension() == ".failed";
			std::error_code rec;
			if (keep_previous || is_failed) keep(f, rec);
			else                            std::filesystem::remove(f, rec);
			if (rec)
				std::cerr << WARN "Could not dispose of the earlier run's snapshot "
				             "marker " << f.string() << " (" << rec.message()
				          << "); it is not a snapshot and is never loaded, so the "
				             "clean start continues." << std::endl;
		}
		return std::string();
	}


	int swmm_triton::highest_live_marker_above(int checkpoint_id) const
	{
		if (snapshot_path_stem.empty()) return -1;

		const std::filesystem::path stem(snapshot_path_stem);
		const std::filesystem::path dir = stem.parent_path();
		const std::string prefix = stem.filename().string() + "_cp";

		long highest = -1;
		std::error_code ec;
		for (const auto& e : std::filesystem::directory_iterator(dir, ec))
		{
			if (ec) break;
			long id = 0;
			std::string suffix;
			if (!parse_snapshot_entry_name(e.path().filename().string(), prefix, &id, &suffix))
				continue;
			if (suffix.empty() || id <= (long) checkpoint_id || id <= highest) continue;
			// A marker beside a published name at the same id has lapsed: the
			// later write at that id succeeded.
			std::error_code sec;
			if (std::filesystem::exists(snapshot_path_for((int) id), sec)) continue;
			highest = id;
		}
		return (int) highest;
	}


	void swmm_triton::replay_exchange_history(value_t up_to_time, int checkpoint_id,
	                                          const char* reason)
	{
		if (rank_ != 0) return;
		const long rec_count = position_exchange_log(up_to_time, /*replay_steps=*/true);
		// The text through "t=" and the number after it stay byte-identical to
		// the pre-sentence form; the [resume-event ...] fields are appended so
		// existing parsers and matchers keep working.
		std::cerr << IN "SWMM exchange history replayed to t=" << up_to_time
		          << " s (" << rec_count << " steps); resuming live segment"
		          << " [resume-event checkpoint=" << checkpoint_id
		          << " path=replay reason=" << (reason ? reason : "absent") << "]"
		          << std::endl;
	}


	long swmm_triton::position_exchange_log(value_t up_to_time, bool replay_steps)
	{
		if (rank_ != 0) return 0;

		std::size_t header_bytes = EXCHANGE_LOG_HEADER_BYTES;
		const std::size_t record_bytes = sizeof(value_t) * (1 + exchange_num_nodes);
		const value_t EPS = (value_t)1e-6;

		std::ifstream in(exchange_log_path, std::ios::binary);
		if (!in.is_open())
		{
			std::cerr << ERROR "Coupled TRITON-SWMM resume requires the exchange-replay side-file,\n"
			          << "         but it was not found: " << exchange_log_path << "\n"
			          << "         This checkpoint predates the resume fix (no side-file was written).\n"
			          << "         Re-run this coupled simulation from a clean start (checkpoint_id=0)."
			          << std::endl;
			exit(EXIT_FAILURE);
		}

		// --- validate header, in the order the diagnostics depend on ---
		const exchange_log_header_t hdr = read_exchange_log_header(in);
		const exchange_header_status st =
			validate_exchange_log_header(hdr,
			                             static_cast<int32_t>(exchange_num_nodes),
			                             EXCHANGE_LOG_VALUE_WIDTH,
			                             coupled_substep != 0 ? EXCHANGE_LOG_FLAG_SUBSTEP : 0);

		if (st == exchange_header_status::bad_magic)
		{
			std::cerr << ERROR "Exchange-replay side-file has a bad/missing header: "
			          << exchange_log_path << "\n";
			if (hdr.magic == EXCHANGE_LOG_MAGIC)
				std::cerr << "         It carries the pre-versioning (V1) magic, which recorded no\n"
			          << "         stored float width and so could not be replayed safely.\n";
			std::cerr << "         Re-run this coupled simulation from a clean start (checkpoint_id=0)."
			          << std::endl;
			exit(EXIT_FAILURE);
		}
		if (st == exchange_header_status::node_count_mismatch)
		{
			std::cerr << ERROR "Exchange-replay side-file node count (" << hdr.num_nodes
			          << ") does not match this run (" << exchange_num_nodes
			          << "). The .inp / coupling changed between runs." << std::endl;
			exit(EXIT_FAILURE);
		}
		if (st == exchange_header_status::value_width_mismatch)
		{
			std::cerr << ERROR "Exchange-replay side-file stores " << hdr.value_width
			          << "-byte values but this build's value_t is " << EXCHANGE_LOG_VALUE_WIDTH
			          << " bytes.\n"
			          << "         The side-file was written by a build of the other precision\n"
			          << "         (USE_SINGLE_PRECISION differs). Replaying it would stride every\n"
			          << "         record wrongly. Re-run with the writing build's precision, or\n"
			          << "         from a clean start (checkpoint_id=0)." << std::endl;
			exit(EXIT_FAILURE);
		}
		if (st == exchange_header_status::unknown_coupling_flags)
		{
			std::cerr << ERROR "Exchange-replay side-file " << exchange_log_path << " carries coupling flags "
			          << hdr.coupling_flags << ", which this build does not know." << std::endl;
			exit(EXIT_FAILURE);
		}
		if (st == exchange_header_status::coupling_flags_mismatch)
		{
			std::cerr << ERROR "Exchange-replay side-file was written with swmm_substep="
			          << ((hdr.coupling_flags & EXCHANGE_LOG_FLAG_SUBSTEP) != 0 ? 1 : 0)
			          << " but this run has swmm_substep=" << coupled_substep
			          << ". A resume must use the cfg the run started with; replaying under the other"
			          << " setting would rebuild another SWMM state. coupling_flags_mismatch." << std::endl;
			exit(EXIT_FAILURE);
		}
		header_bytes = hdr.header_bytes();

		// --- the driven outfalls' stage file (only with outfalls listed) ---
		// Each SWMM step wrote one outfall_stage.bin record beside its side-file record,
		// so the two files are walked in step: the replay sets the logged stage before
		// each replayed swmm_step (the stage changes the routing, so a replay without it
		// would rebuild another SWMM state), and the last kept record gives the backflow
		// rate the resumed segment holds until its first SWMM step.
		std::ifstream stage_in;
		std::vector<char> stage_rec, stage_last;
		std::vector<double> stage_v, qout_v, qback_v;
		const int n_driven = driven.n();
		const std::size_t stage_bytes = outfall_stage_record_bytes(n_driven);
		if (driven_active())
		{
			outfall_stage_path_ = capture_dir_ + OUTFALL_STAGE_NAME;
			stage_in.open(outfall_stage_path_, std::ios::binary);
			if (!stage_in.is_open())
			{
				std::cerr << ERROR "Coupled TRITON-SWMM resume with swmm_driven_outfalls requires the outfall stage file,\n"
				          << "         but it was not found: " << outfall_stage_path_ << "\n"
				          << "         Re-run this coupled simulation from a clean start (checkpoint_id=0)."
				          << std::endl;
				exit(EXIT_FAILURE);
			}
			const diag_log::position_status sst =
				diag_log::validate_header(diag_log::read_header(stage_in), MAGIC_OUTFALL_STAGE, static_cast<int32_t>(n_driven));
			if (sst != diag_log::position_status::ok)
			{
				std::cerr << ERROR "Cannot resume " << outfall_stage_path_ << ": "
				          << diag_log::capture_file::describe(sst)
				          << ".\n         Re-run this coupled simulation from a clean start (checkpoint_id=0)."
				          << std::endl;
				exit(EXIT_FAILURE);
			}
			stage_rec.assign(stage_bytes, 0);
			stage_last.assign(stage_bytes, 0);
			stage_v.assign((std::size_t)n_driven, 0.0);
			qout_v.assign((std::size_t)n_driven, 0.0);
			qback_v.assign((std::size_t)n_driven, 0.0);
			std::fill(driven.resume_q_back.begin(), driven.resume_q_back.end(), 0.0);
			write_driven_sidecar();
		}

		// --- walk records 0..up_to_time (SWMM-only, rank 0) ---
		// With replay_steps each record is pushed through swmm_step, rebuilding
		// SWMM's state and its .out/stats for the full window. Without it the
		// records are only counted: the snapshot has already restored the state
		// those steps would have produced, and the walk exists solely to find
		// where the live segment starts.
		std::vector<value_t> q(exchange_num_nodes);
		value_t dt;
		double elapsed = 0.0;          // swmm_step writes elapsed days here; not used by TRITON
		value_t cum = (value_t)0.0;
		long rec_count = 0;

		while (true)
		{
			in.read(reinterpret_cast<char*>(&dt), sizeof(value_t));
			if (in.gcount() != (std::streamsize)sizeof(value_t)) break;                       // EOF/partial
			in.read(reinterpret_cast<char*>(q.data()), sizeof(value_t) * exchange_num_nodes);
			if (in.gcount() != (std::streamsize)(sizeof(value_t) * exchange_num_nodes)) break; // partial -> stop
			if (driven_active())
			{
				stage_in.read(stage_rec.data(), (std::streamsize)stage_bytes);
				if (stage_in.gcount() != (std::streamsize)stage_bytes) break;                 // partial -> stop
			}
			if (cum >= up_to_time - EPS) break;                                               // reached t_k
			if (driven_active())
			{
				decode_outfall_stage_record(stage_rec.data(), n_driven, stage_v.data(), qout_v.data(), qback_v.data(), nullptr);
				stage_last = stage_rec;
				if (replay_steps)
					for (int i = 0; i < n_driven; ++i)
						swmm_setValue(swmm_NODE_HEAD, driven.node_idx[i],
						              driven_stage_to_model_units(stage_v[(std::size_t)i], driven.us_units));
			}
			if (replay_steps)
				stop_on_swmm_error(swmm_step(&elapsed, q.data(), global_new_depth, dt), "swmm_step",
				                   "while replaying the exchange history for this resume");
			cum += dt;
			rec_count++;
		}
		in.close();
		stage_in.close();

		if (cum < up_to_time - EPS)
		{
			std::cerr << ERROR "Exchange-replay side-file is incomplete for this checkpoint: reached\n"
			          << "         t=" << cum << " s but checkpoint_id requires " << up_to_time
			          << " s (side-file/checkpoint mismatch, e.g. truncated by a hard kill).\n"
			          << "         Re-run this coupled simulation from a clean start (checkpoint_id=0)."
			          << std::endl;
			exit(EXIT_FAILURE);
		}

		// --- drop any stale tail (a previous longer allocation) and any partial kill-record,
		//     so appending the live segment yields a clean 0..end series ---
		std::error_code ec;
		std::filesystem::resize_file(exchange_log_path, header_bytes + (std::size_t)rec_count * record_bytes, ec);
		if (ec)
		{
			std::cerr << ERROR "Could not resize exchange-replay side-file: " << ec.message() << std::endl;
			exit(EXIT_FAILURE);
		}

		// --- reopen for append: the live segment continues the series after the
		//     records walked above. The side-file stays a complete 0..end series
		//     whichever path positioned it, so a later resume can still take the
		//     replay fallback if its snapshot is missing. ---
		exchange_log.close();
		exchange_log.open(exchange_log_path, std::ios::binary | std::ios::app);
		if (!exchange_log.is_open())
		{
			std::cerr << ERROR "Could not reopen exchange-replay side-file for append: "
			          << exchange_log_path << std::endl;
			exit(EXIT_FAILURE);
		}

		// Both resume routes (the replay and the snapshot) end here, so this is the one
		// site that positions the declared capture files at t_k. It runs after the
		// side-file's own validation, which refuses most bad resumes first. The snapshot
		// route can still stop afterwards (output_positionForResume); that leaves the
		// capture files truncated to t_k, which is where a repeated resume truncates them
		// again, so the files stay consistent with the checkpoint either way.
		diag_log::open_resume_all(diag_files, (double)up_to_time);

		// The driven outfalls' stage file, positioned by the same rule: truncated to its
		// last complete record at t_k and reopened for append. Its records pair one to one
		// with the side-file's, so the side-file's own count is the authority for how many
		// belong to the resumed segment's past (diag_log's stamp walk would read the same
		// number where the stamps agree, and a count cannot drift with the build's width).
		if (driven_active())
		{
			const diag_log::position_result pr =
				diag_log::position_binary(outfall_stage_path_, MAGIC_OUTFALL_STAGE, static_cast<int32_t>(n_driven),
				                          outfall_stage_count_reader(n_driven, rec_count), DBL_MAX);
			if (pr.status != diag_log::position_status::ok || pr.records != rec_count)
			{
				std::cerr << ERROR "Cannot resume " << outfall_stage_path_ << ": it holds " << pr.records
				          << " complete records up to the checkpoint but the exchange side-file holds " << rec_count
				          << ".\n         Re-run this coupled simulation from a clean start (checkpoint_id=0)."
				          << std::endl;
				exit(EXIT_FAILURE);
			}
			outfall_stage_log_.close();
			outfall_stage_log_.open(outfall_stage_path_, std::ios::binary | std::ios::app);
			if (!outfall_stage_log_.is_open()) diag_log::fatal("could not reopen " + outfall_stage_path_ + " for append");
			// The rate the last SWMM step before t_k asked the surface for, held by the resumed
			// segment until its next SWMM step (only a coupling interval above 1 reaches it).
			if (rec_count > 0)
			{
				decode_outfall_stage_record(stage_last.data(), n_driven, stage_v.data(), qout_v.data(), qback_v.data(), nullptr);
				for (int i = 0; i < n_driven; ++i)
					driven.resume_q_back[(std::size_t)i] = qout_v[(std::size_t)i] < 0.0 ? -qout_v[(std::size_t)i] : 0.0;
			}
		}

		return rec_count;
	}


	// ---------------------------------------------------------------------------
	// Full-precision state snapshot: one file per checkpoint id, keyed rather
	// than rolling (see snapshot_path_stem) so a resume from an older checkpoint
	// takes the replay instead of loading a state from the future of its t_k.
	// ---------------------------------------------------------------------------

	std::string swmm_triton::snapshot_path_for(int checkpoint_id) const
	{
		return snapshot_path_stem + "_cp" + std::to_string(checkpoint_id) + ".snapshot";
	}


	// ".part" must match SNAPSHOT_PART_SUFFIX in snapshot.c: the resume has to
	// find the file the writer named. ".killed" is what the resume renames a
	// surviving ".part" to, so the cut-off write stays visible to an operator.
	std::string swmm_triton::snapshot_part_path_for(int checkpoint_id) const
	{
		return snapshot_path_for(checkpoint_id) + ".part";
	}


	std::string swmm_triton::snapshot_killed_path_for(int checkpoint_id) const
	{
		return snapshot_path_for(checkpoint_id) + ".killed";
	}


	// ".failed" is the WRITER's marker and must match SNAPSHOT_FAILED_SUFFIX in
	// snapshot.c.
	std::string swmm_triton::snapshot_failed_path_for(int checkpoint_id) const
	{
		return snapshot_path_for(checkpoint_id) + ".failed";
	}


	void swmm_triton::write_state_snapshot(int checkpoint_id)
	{
		if (rank_ != 0) return;
		if (snapshot_path_stem.empty()) return;   // snapshots disabled by cfg, or init_swmm not run

		// Flush the .out first so the period count the snapshot is about to
		// record is a claim about bytes on disk: fwrite is stdio-buffered, and a
		// hard kill after the snapshot write would otherwise leave the resumed
		// run seeking past EOF into a zero-filled hole that parses as data.
		output_flush();

		const std::string path = snapshot_path_for(checkpoint_id);
		if (snapshot_save(path.c_str()) != 0)
		{
			// Not fatal: aborting a live run over one checkpoint's snapshot trades
			// a certain large loss for an uncertain small one. Nothing is
			// published (snapshot_save renames into place only after its length
			// check). The two texts are keyed on one read of the ".failed"
			// marker, because the next resume differs on exactly that fact: it
			// stops on a ".failed"; with no marker the orchestration resumes from
			// the newest published snapshot below, and a launch at this
			// checkpoint itself replays.
			const std::string failed = snapshot_failed_path_for(checkpoint_id);
			std::error_code fec;
			const bool haveFailed = std::filesystem::exists(failed, fec);
			std::cerr << WARN "Could not write SWMM state snapshot: " << path << "\n";
			if (haveFailed)
				std::cerr << "         Nothing was published under that name. The "
				             "writer refused the model state or failed its own length "
				             "check, and kept " << failed << ", so a resume from "
				             "checkpoint " << checkpoint_id << " will STOP with an "
				             "error naming it." << std::endl;
			else
				std::cerr << "         Nothing was published under that name and no "
				             "marker was kept. A resume should start from the newest "
				             "published snapshot below checkpoint " << checkpoint_id
				          << "; a resume launched at checkpoint " << checkpoint_id
				          << " itself replays the exchange history." << std::endl;
			return;
		}

		// Keep at most the current and the immediately previous snapshot; the
		// exchange side-file remains the unbounded-history fallback.
		// swmm_snapshot_keep_all skips the prune (which route a resume takes
		// then no longer depends on how far the run advanced).
		if (!snapshot_keep_all && checkpoint_id >= 2)
		{
			std::error_code ec;
			std::filesystem::remove(snapshot_path_for(checkpoint_id - 2), ec);
		}
	}


	swmm_triton::SnapshotRestore
	swmm_triton::try_restore_state_snapshot(int checkpoint_id, value_t up_to_time)
	{
		if (rank_ != 0) return SnapshotRestore::Absent;
		if (snapshot_path_stem.empty()) return SnapshotRestore::Absent;

		const std::string path = snapshot_path_for(checkpoint_id);

		// THE KILLED-WRITE CONSULTATION, published artifact first. Under the
		// temp-then-rename publish a snapshot at N exists only after a complete
		// write, so a published snapshot proves any marker at N stale (Arm 1).
		// Arm 2 keys on ".part" OR ".killed" OR ".failed": keyed on ".part"
		// alone, the rename below would make every resume after the first see
		// only a ".killed", fall through to Absent and enter the replay with no
		// refusal. Arm 3 is the snapshot load below, unchanged.
		{
			const std::string part   = snapshot_part_path_for(checkpoint_id);
			const std::string killed = snapshot_killed_path_for(checkpoint_id);
			const std::string failed = snapshot_failed_path_for(checkpoint_id);
			std::error_code   ec;

			// Each name is read once: two reads of one name can disagree under a
			// concurrent writer, and the arm and its message would then describe
			// two different directory states.
			const bool havePublished = std::filesystem::exists(path,   ec);
			const bool havePart      = std::filesystem::exists(part,   ec);
			const bool haveKilled    = std::filesystem::exists(killed, ec);
			const bool haveFailed    = std::filesystem::exists(failed, ec);

			if (havePublished)
			{
				// ARM 1 -- the marker has lapsed; remove it where it is superseded.
				// A ".failed" is evidence of a writer failure and only a clean
				// start disposes of it.
				if (haveKilled) std::filesystem::remove(killed, ec);
			}
			else if (havePart || haveKilled || haveFailed)
			{
				// ARM 2 -- the marker is LIVE.
				if (havePart)
				{
					std::error_code rec;
					std::filesystem::rename(part, killed, rec);
					if (rec)
						std::cerr << WARN "Could not rename the killed-write marker "
						          << part << " to " << killed << " (" << rec.message()
						          << "); the refusal below still holds." << std::endl;
				}

				// The highest complete snapshot this run can actually find, by
				// existence check: cp{N-1} may not exist (the first checkpoint
				// written is 1, and keep-2 may have pruned it).
				int highest = -1;
				for (int cid = checkpoint_id - 1; cid >= 1; --cid)
				{
					std::error_code sec;
					if (std::filesystem::exists(snapshot_path_for(cid), sec))
					{ highest = cid; break; }
				}

				// Precedence ".failed" over ".killed" over ".part": the writer's own
				// verified failure is the most specific diagnosis, and it STOPS
				// where a cut-off write may resume from an earlier snapshot. The
				// losing markers stay; the precedence only selects the route.
				if (haveFailed)
				{
					// The opt-in override, swmm_snapshot_failed_replay=1, for a run
					// that needs correct results now: the same full replay an Absent
					// snapshot takes, so its results are that route's. The marker is
					// kept (the only evidence of the failure, and it sends every
					// later resume here again); no stop line is printed, and the
					// replay marker carries the one resume-event row. Only ".failed"
					// reaches here, so a cut-off write keeps its step-back route.
					if (snapshot_failed_replay)
					{
						std::cerr << WARN "Coupled resume at checkpoint " << checkpoint_id
						          << ": the SWMM state snapshot write for this checkpoint "
						             "was REFUSED by the writer or FAILED its own length "
						             "check, and swmm_snapshot_failed_replay=1 is set, so "
						             "this resume takes the FULL EXCHANGE REPLAY from t=0 "
						             "instead of stopping.\n"
						          << "         The marker " << failed << " is kept. The "
						             "cause of the failed write is NOT diagnosed or "
						             "cleared: a full disk or a structural defect in the "
						             "model state that produced it may still be present, "
						             "and the next checkpoint's snapshot write may fail "
						             "the same way.\n"
						          << "         The replay reproduces the run's state "
						             "exactly; it costs time that grows with t="
						          << up_to_time << " s." << std::endl;
						return SnapshotRestore::FailedWriteReplay;
					}

					// A failed or refused write STOPS, with or without an earlier
					// snapshot, and offers none as a route: its cause (a full disk,
					// or a structural defect in the model state) would still be
					// present on a resume from an earlier one.
					std::cerr << ERROR "Coupled resume refused at checkpoint "
					          << checkpoint_id << ": the SWMM state snapshot write "
					             "for this checkpoint was REFUSED by the writer or "
					             "FAILED its own length check.\n"
					          << "         The marker " << failed << " survives and "
					             "no snapshot was ever published at " << path << ". "
					             "A marker holding one text line records a refusal of "
					             "the model state; one holding snapshot bytes records "
					             "a write that did not match what the running model "
					             "requires.\n"
					          << "         This resume STOPS, and it does not continue "
					             "from an earlier snapshot, because the cause may still "
					             "be present. Inspect the marker and clear the cause "
					             "before relaunching.\n"
					          << "         To get correct results now without "
					             "diagnosing the cause, relaunch with "
					             "swmm_snapshot_failed_replay=1 in the cfg, which takes "
					             "the full exchange replay from t=0 instead of stopping."
					          << std::endl;
				}
				else
				{
					std::cerr << ERROR "Coupled resume refused at checkpoint "
					          << checkpoint_id << ": the SWMM state snapshot write "
					             "for this checkpoint was KILLED before it completed.\n"
					          << "         The marker " << killed << " survives and no "
					             "snapshot was ever published at " << path << ". That "
					             "is a measured cause, not an inference: nothing but an "
					             "interrupted write leaves this pair of states.\n";

					if (highest >= 1)
						std::cerr << "         The highest COMPLETE snapshot found below "
						             "this checkpoint is " << snapshot_path_for(highest)
						          << " (checkpoint " << highest << "); resuming this "
						             "member from there is the cheap route.\n";
					else
						std::cerr << "         NO complete snapshot exists below this "
						             "checkpoint, so a clean start (checkpoint_id=0) is "
						             "the only route.\n";

					std::cerr << "         The exchange replay is NOT offered as a "
					             "substitute. It was measured at 11,107 s on a run that "
					             "was cancelled still replaying, and each successive "
					             "resume replays a longer prefix, so the sequence does "
					             "not converge."
					          << std::endl;
				}

				// One machine-readable line per resume, for the orchestration that
				// relaunches the run. Parsed by the toolkit: no colour prefix, and
				// not to be reworded. A cut-off write with a published snapshot
				// below steps back to it; a failed write stops (the snapshot below
				// is named for information only); with nothing published below only
				// a clean start remains, and the reason names the marker found.
				if (highest >= 1 && !haveFailed)
					std::cerr << "SWMM snapshot step-back required: checkpoint "
					          << checkpoint_id << " unusable [resume-event checkpoint="
					          << checkpoint_id << " path=step-back reason=killed-write"
					             " target=" << highest << "]" << std::endl;
				else if (highest >= 1)
					std::cerr << "SWMM snapshot stop: checkpoint " << checkpoint_id
					          << " unusable [resume-event checkpoint=" << checkpoint_id
					          << " path=stop reason=write-failed target=" << highest
					          << "]" << std::endl;
				else
					std::cerr << "SWMM snapshot step-back impossible: checkpoint "
					          << checkpoint_id << " unusable, no published snapshot "
					             "below it [resume-event checkpoint=" << checkpoint_id
					          << " path=clean-start reason="
					          << (haveFailed ? "write-failed" : "killed-write")
					          << " target=0]" << std::endl;

				return SnapshotRestore::KilledWrite;
			}
		}

		char msg[512];
		msg[0] = '\0';

		const int rc = snapshot_load(path.c_str(), msg, (int)sizeof(msg));
		if (rc != SNAPSHOT_OK)
		{
			if (rc == SNAPSHOT_ABSENT)
			{
				std::cerr << INFO "SWMM state snapshot not used (" << msg << ").\n"
				          << "         Falling back to replaying the exchange history."
				          << std::endl;
				return SnapshotRestore::Absent;
			}
			// No cause is named: msg carries the quantity that disagreed. A
			// writer aborting mid-payload produced exactly this refusal on files
			// written by the build that read them, so "different build or
			// corrupt" was not a safe attribution.
			std::cerr << ERROR "SWMM state snapshot is present but UNUSABLE ("
			          << msg << ").\n"
			          << "         Refusing to continue. The file exists and "
			             "disagrees with this build's reader; the parenthesis "
			             "above carries the specific quantity that disagreed, "
			             "and no cause is asserted here.\n"
			          << "         Re-run from a clean start (checkpoint_id=0). "
			             "The exchange replay is an exit only where a replay "
			             "side-file covering this checkpoint survives, and the "
			             "campaign that produced this code path measured "
			             "replayed=0 across all 45 of its per-model logs -- so "
			             "do not count on it without checking." << std::endl;
			return SnapshotRestore::Unreadable;
		}

		// The snapshot restored SWMM's accumulators and routing state, but the
		// array TRITON reads is filled at exactly one site inside routing_execute,
		// which no restore passes through. Call the factored-out writer rather
		// than duplicating its loop: it walks the slot map routing_setCouplingNodes
		// built, which defines the coupling-node index space.
		// The replay fallback must NOT call it: its steps have already left
		// global_new_depth[] at exactly these values.
		routing_exportInflowNodeDepths(global_new_depth);

		// Position the side-file so the live segment appends after t_k without
		// replaying: the state those steps would have produced is already restored.
		const long rec_count = position_exchange_log(up_to_time, /*replay_steps=*/false);

		// Position the .out for the resumed segment from the restored Nperiods.
		// A failure here cannot fall back: the accumulators are already restored
		// and a replay on top of them would double-apply the 0..t_k prefix.
		{
			char pmsg[512];
			pmsg[0] = '\0';
			if (output_positionForResume(pmsg, (int)sizeof(pmsg)) != 0)
			{
				std::cerr << ERROR "SWMM state snapshot loaded but the binary output "
				             "file cannot carry the resumed segment (" << pmsg << ").\n"
				          << "         Refusing to continue: falling back to the exchange replay\n"
				          << "         would re-apply the 0..t_k prefix on top of restored state.\n"
				          << "         Re-run from a clean start (checkpoint_id=0)." << std::endl;
				return SnapshotRestore::OutputMismatch;
			}
		}

		// Same "...to t=" shape as the replay marker so one matcher discriminates both.
		std::cerr << IN "SWMM state restored from snapshot to t=" << up_to_time
		          << " s (" << rec_count << " steps skipped); resuming live segment"
		          << " [resume-event checkpoint=" << checkpoint_id
		          << " path=snapshot]"
		          << std::endl;

		// THE STEP-BACK CONFIRMATION. A live marker above this checkpoint means
		// the orchestration stepped back over an unusable one, and this line
		// records both ids in the log of the launch that actually resumes (the
		// launch that found the unusable checkpoint may have had its log
		// overwritten). Same parsed contract as the KilledWrite line.
		const int stepped_from = highest_live_marker_above(checkpoint_id);
		if (stepped_from >= 1)
			std::cerr << "SWMM snapshot step-back taken: resumed from checkpoint "
			          << checkpoint_id << " [resume-event checkpoint=" << checkpoint_id
			          << " path=step-back-taken from=" << stepped_from << "]"
			          << std::endl;
		return SnapshotRestore::Restored;
	}


	const char* swmm_triton::classify_missing_snapshot(int checkpoint_id) const
	{
		if (rank_ != 0 || snapshot_path_stem.empty()) return "absent";

		// All three verdicts ground out in the same errno; the discriminator is
		// the shape of the snapshot series on disk: no snapshot at all means the
		// run predates the mechanism, a snapshot for a HIGHER id means keep-2
		// pruned the one this resume wants, anything else is a plain miss.
		const std::filesystem::path stem(snapshot_path_stem);
		const std::filesystem::path dir = stem.parent_path();
		const std::string prefix = stem.filename().string() + "_cp";

		bool any = false, higher = false;
		std::error_code ec;
		for (const auto& e : std::filesystem::directory_iterator(dir, ec))
		{
			if (ec) break;
			const std::string name = e.path().filename().string();
			if (name.rfind(prefix, 0) != 0) continue;
			if (e.path().extension() != ".snapshot") continue;
			const std::string idtxt =
				name.substr(prefix.size(), name.size() - prefix.size() - 9);
			if (idtxt.empty() ||
			    idtxt.find_first_not_of("0123456789") != std::string::npos) continue;
			any = true;
			if (std::stol(idtxt) > (long)checkpoint_id) higher = true;
		}
		if (!any)   return "pre-snapshot-checkpoint";
		if (higher) return "retention-collision";
		return "absent";
	}


	int swmm_triton::calc_swmm_node_col(value_t  node_x, value_t  xllc, value_t  cell_size_)
	{
		return ceil(((node_x - xllc) / cell_size_)+1e-16) - 1;
	}


	int swmm_triton::calc_swmm_node_row(value_t  node_y, value_t  yllc, value_t  cell_size_, int nrows)
	{
		return ceil((nrows - ((node_y - yllc) / cell_size_))+1e-16) - 1;
	}

	void swmm_triton::local_to_global(value_t*  local, value_t*  global, int* dict)
	{
		for(int i=0;i<global_num_of_swmm_links;i++){
			global[dict[i]]=local[i];
		}
	}


	void swmm_triton::global_to_local(value_t*  global, value_t*  local, int* dict)
	{
		for(int i=0;i<global_num_of_swmm_links;i++){
			local[i]=global[dict[i]];
		}

	}




/** @brief It computes the flow exchange (in ft3/s) between TRITON and SWMM for each swmm node
*
*  @param size Array size
*  @param dx Cell size
*  @param dt Time step size
*  @param h_arr Water depth array
*  @param qx_arr Discharge in x direction array
*  @param qy_arr Discharge in y direction array
*  @param hextra Minimum depth (tolerance below water is at rest)
*  @param pos_arr Flow location position array
*	@param swmm_loss Manhole's loss coefficient
*	@param swmm_d Manhole's diameter
*	@param swmm_max_depth maximumDepth: distance between the bed of the flume and the invert level of the sewer
*	@param swmm_new_depth new_depth: pressure head in the pipe
*	@param exchange_q flow exchange between TRITON and SWMM
*/

	/** @brief One coupling node's exchange flow (m3/s, positive into the cell) for a
	 *  surface depth hij: the three cases of the single-node kernel, unchanged. Used
	 *  only for cells holding several nodes; a one-node cell keeps the original code.
	 */
	template<typename T>
	KOKKOS_INLINE_FUNCTION T coupled_node_flow(T hij, T new_depth, T max_depth, T loss, T diam)
	{
		T flow = 0.0;
		T areaM = PI_*0.25*diam*diam;
		if(hij>0.0 && new_depth <= max_depth){
			flow=-(2.0/3.0)*loss*PI_*diam*sqrt(2.0*_G_*hij)*hij;
		}
		else if(hij>0.0 && new_depth <= max_depth + hij){
			flow=-loss*areaM*sqrt(2.0*_G_*(hij + max_depth - new_depth));
		}
		else if(new_depth > max_depth + hij){
			flow=loss*areaM*sqrt(2.0*_G_*(new_depth - max_depth - hij ) );
		}
		return flow;
	}

	/** @brief The exchange of every coupling node in cell c, applied to the cell.
	 *
	 *  A cell with one node runs the single-node arithmetic verbatim, so a model
	 *  with one node per cell gives the bytes it always did. With several nodes,
	 *  every node's flow is computed from the cell's depth before any is applied
	 *  (all manholes see one water surface, so node order changes nothing); if the
	 *  outflows would take the cell below zero they are scaled down together so the
	 *  cell ends at exactly zero, and no node takes more than its own computed flow.
	 *  One thread owns the cell, so no two threads write it.
	 */
	template<typename T>
	KOKKOS_INLINE_FUNCTION void exchange_one_coupled_cell(int c, const int *cell_start, const int *cell_nodes,
		T dx, T dt, T *h_arr, T *qx_arr, T *qy_arr, T hextra, const int *pos_arr,
		const T *swmm_loss, const T *swmm_d, const T *swmm_max_depth, const T *swmm_new_depth, T *exchange_q,
		T *hold_out = nullptr, T *new_depth_out = nullptr, T *scale_out = nullptr)
	{
		const int first = cell_start[c];
		const int count = cell_start[c + 1] - first;
		if (count == 1) {
			const int id = cell_nodes[first];
			T flow=0.0;
			int sid = pos_arr[id];
			T hij = h_arr[sid];
			T hold = hij;
			T new_depth=swmm_new_depth[id];
			T max_depth=swmm_max_depth[id];
			T loss=swmm_loss[id];
			T diam=swmm_d[id];
			T areaM = PI_*0.25*diam*diam;                       // Manhole's area
			if (hold_out != nullptr) {          // pre-exchange depth capture: records only, changes no state
				hold_out[id] = hold;
				new_depth_out[id] = new_depth;
				scale_out[id] = 1.0;
			}


		   // Case 1 (Surface to sewer - weir-type equation)
			if(hij>0.0 && new_depth <= max_depth){
				flow=-(2.0/3.0)*loss*PI_*diam*sqrt(2.0*_G_*hij)*hij;
			}
			// Case 2 (Surface to sewer)
			else if(hij>0.0 && new_depth <= max_depth + hij){
				flow=-loss*areaM*sqrt(2.0*_G_*(hij + max_depth - new_depth));
			}
			// Case 3 (Sewer to surface)
			else if(new_depth > max_depth + hij){
				flow=loss*areaM*sqrt(2.0*_G_*(new_depth - max_depth - hij ) );
			}

			T h_src = (flow * dt) / (dx * dx);
			hij += h_src;

			//if water is below hextra, velocities are removed
			if (hij < hextra)
			{
				//negative water removed
				if (hij < EPS12)
				{
					hij = 0.0;
					flow=-hold*dx*dx/dt;
				}

				qx_arr[sid] = 0.0;
				qy_arr[sid] = 0.0;
			}

			h_arr[sid]=hij;
			exchange_q[id]=-flow/FT3_TO_M3_FACTOR; // m3/s to ft3/s
			return;
		}

		const int sid = pos_arr[cell_nodes[first]];
		const T hold = h_arr[sid];
		T in_sum = 0.0, out_sum = 0.0;
		for (int k = first; k < first + count; ++k) {
			const int id = cell_nodes[k];
			const T f = coupled_node_flow(hold, swmm_new_depth[id], swmm_max_depth[id], swmm_loss[id], swmm_d[id]);
			if (f > 0.0) in_sum += f; else out_sum += f;
		}
		T hij = hold + ((in_sum + out_sum) * dt) / (dx * dx);
		T scale = 1.0;
		if (hij < 0.0) {
			// The limiter: the outflows together take the cell's prior water plus the
			// inflows this step, and no more, so the cell ends at exactly zero.
			if (out_sum < 0.0) {
				scale = (-(hold * dx * dx / dt) - in_sum) / out_sum;
				if (scale < 0.0) scale = 0.0;
				if (scale > 1.0) scale = 1.0;
			}
			hij = 0.0;
		}
		if (hij < hextra) {
			qx_arr[sid] = 0.0;
			qy_arr[sid] = 0.0;
		}
		h_arr[sid] = hij;
		for (int k = first; k < first + count; ++k) {
			const int id = cell_nodes[k];
			if (hold_out != nullptr) {
				hold_out[id] = hold;
				new_depth_out[id] = swmm_new_depth[id];
				scale_out[id] = scale;
			}
			T f = coupled_node_flow(hold, swmm_new_depth[id], swmm_max_depth[id], swmm_loss[id], swmm_d[id]);
			if (f < 0.0) f *= scale;
			exchange_q[id] = -f/FT3_TO_M3_FACTOR; // m3/s to ft3/s
		}
	}

	template<typename T>
	void compute_swmm_triton_exchange(int ncells, const int *cell_start, const int *cell_nodes, T dx, T dt,
	T *h_arr, T *qx_arr, T *qy_arr, T hextra, int *pos_arr,
	T *swmm_loss, T *swmm_d, T *swmm_max_depth, T *swmm_new_depth, T *exchange_q,
	T *hold_out = nullptr, T *new_depth_out = nullptr, T *scale_out = nullptr)
	{
		#include "kokkos_utils.h"
		triton::parallel_for( AUTO_LABEL() , ncells , KOKKOS_LAMBDA (int c) {
			exchange_one_coupled_cell(c, cell_start, cell_nodes, dx, dt, h_arr, qx_arr, qy_arr, hextra, pos_arr,
			                          swmm_loss, swmm_d, swmm_max_depth, swmm_new_depth, exchange_q,
			                          hold_out, new_depth_out, scale_out);
		});
	}

	/** @brief One cell's end-of-step exchange (DR-5), applied to the cell.
	 *
	 *  With swmm_exchange_end_of_step=1 all junctions of a cell are solved
	 *  together: the one unknown is the cell depth h1 at the end of the step.
	 *  Each junction's sewer level at the end of the step is y + R(q + P), and
	 *  the sum of the exchanges q_i times dt equals the change of the cell
	 *  (h0 - h1) times dx^2. f(h1) = h1 - h0 + (dt/dx^2) sum_i q_i(h1) grows
	 *  steadily with h1, so a fixed number of bisection halvings finds the root
	 *  independently of the rank count. Where f(0) > 0 the cell cannot go below
	 *  zero: the exchanges into the sewer (q > 0) are scaled together so the
	 *  cell ends at exactly zero, and an inflow from the sewer is not scaled --
	 *  the present limiter. The exchange written is q / FT3_TO_M3_FACTOR (ft3/s,
	 *  positive into the sewer).
	 *
	 *  @param swmm_coupling_a  per node: A, the area SWMM divided by in its last
	 *                          step, m2 (0 where it divided by none)
	 *  @param swmm_coupling_s  per node: S, the reaction of the pipes to the
	 *                          level, m2/s
	 *  @param swmm_coupling_p  per node: P, the other flow into the junction,
	 *                          m3/s
	 */
	template<typename T>
	KOKKOS_INLINE_FUNCTION void exchange_end_of_step_cell(int c, const int *cell_start, const int *cell_nodes,
		T dx, T dt, T *h_arr, T *qx_arr, T *qy_arr, T hextra, const int *pos_arr,
		const T *swmm_loss, const T *swmm_d, const T *swmm_max_depth, const T *swmm_new_depth,
		const T *swmm_coupling_a, const T *swmm_coupling_s, const T *swmm_coupling_p, T *exchange_q)
	{
		const int first = cell_start[c];
		const int count = cell_start[c + 1] - first;
		const int sid = pos_arr[cell_nodes[first]];
		const T h0 = h_arr[sid];
		const T cell = dx * dx;
		const T rate = dt / cell;

		T sum0 = 0;
		for (int k = first; k < first + count; ++k) {
			const int id = cell_nodes[k];
			const T R = exchange_end_of_step_rise(swmm_coupling_a[id], swmm_coupling_s[id], dt);
			sum0 += exchange_end_of_step_node(T(0), h0, swmm_new_depth[id], swmm_max_depth[id],
			                                  R, swmm_coupling_p[id], swmm_loss[id], swmm_d[id]);
		}

		T hij = 0;
		T scale = 1;
		bool limited = false;
		if (-h0 + rate * sum0 > 0) {
			// Limiter: the cell ends at exactly zero; only the exchanges into the
			// sewer are scaled.
			T p = 0, n = 0;
			for (int k = first; k < first + count; ++k) {
				const int id = cell_nodes[k];
				const T R = exchange_end_of_step_rise(swmm_coupling_a[id], swmm_coupling_s[id], dt);
				const T qk = exchange_end_of_step_node(T(0), h0, swmm_new_depth[id], swmm_max_depth[id],
				                                       R, swmm_coupling_p[id], swmm_loss[id], swmm_d[id]);
				if (qk > 0) p += qk; else n += qk;
			}
			if (p > 0) {
				scale = (h0 * cell / dt - n) / p;
				if (scale < 0) scale = 0;
				if (scale > 1) scale = 1;
			}
			hij = 0;
			limited = true;
		} else {
			T hi = h0 + 10.0;
			for (int k = first; k < first + count; ++k) {
				const int id = cell_nodes[k];
				if (swmm_new_depth[id] > swmm_max_depth[id])
					hi += swmm_new_depth[id] - swmm_max_depth[id];
			}
			T lo = 0;
			for (int grow = 0; grow < 60; ++grow) {
				T sum = 0;
				for (int k = first; k < first + count; ++k) {
					const int id = cell_nodes[k];
					const T R = exchange_end_of_step_rise(swmm_coupling_a[id], swmm_coupling_s[id], dt);
					sum += exchange_end_of_step_node(hi, h0, swmm_new_depth[id], swmm_max_depth[id],
					                                 R, swmm_coupling_p[id], swmm_loss[id], swmm_d[id]);
				}
				if (hi - h0 + rate * sum >= 0) break;
				hi *= 2.0;
			}
			// A fixed number of halvings in double precision: the root does not
			// depend on the number of ranks.
			for (int it = 0; it < 60; ++it) {
				const T mid = 0.5 * (lo + hi);
				T sum = 0;
				for (int k = first; k < first + count; ++k) {
					const int id = cell_nodes[k];
					const T R = exchange_end_of_step_rise(swmm_coupling_a[id], swmm_coupling_s[id], dt);
					sum += exchange_end_of_step_node(mid, h0, swmm_new_depth[id], swmm_max_depth[id],
					                                 R, swmm_coupling_p[id], swmm_loss[id], swmm_d[id]);
				}
				if (mid - h0 + rate * sum > 0) hi = mid; else lo = mid;
			}
			hij = 0.5 * (lo + hi);
			if (hij < 0) hij = 0;
		}

		// Book exactly the water the cell gives up: h1 = h0 - sum(q) dt / dx^2.
		T sumq = 0;
		for (int k = first; k < first + count; ++k) {
			const int id = cell_nodes[k];
			const T R = exchange_end_of_step_rise(swmm_coupling_a[id], swmm_coupling_s[id], dt);
			T qk = exchange_end_of_step_node(hij, h0, swmm_new_depth[id], swmm_max_depth[id],
			                                 R, swmm_coupling_p[id], swmm_loss[id], swmm_d[id]);
			if (limited && qk > 0) qk *= scale;
			sumq += qk;
			exchange_q[id] = qk / FT3_TO_M3_FACTOR; // m3/s to ft3/s
		}
		hij = h0 - sumq * dt / cell;
		if (hij < 0) hij = 0;
		if (hij < hextra) {
			qx_arr[sid] = 0;
			qy_arr[sid] = 0;
		}
		h_arr[sid] = hij;
	}

	template<typename T>
	void compute_swmm_triton_exchange_end_of_step(int ncells, const int *cell_start, const int *cell_nodes,
		T dx, T dt, T *h_arr, T *qx_arr, T *qy_arr, T hextra, int *pos_arr,
		const T *swmm_loss, const T *swmm_d, const T *swmm_max_depth, const T *swmm_new_depth,
		const T *swmm_coupling_a, const T *swmm_coupling_s, const T *swmm_coupling_p, T *exchange_q)
	{
		#include "kokkos_utils.h"
		triton::parallel_for( AUTO_LABEL() , ncells , KOKKOS_LAMBDA (int c) {
			exchange_end_of_step_cell(c, cell_start, cell_nodes, dx, dt, h_arr, qx_arr, qy_arr, hextra, pos_arr,
			                          swmm_loss, swmm_d, swmm_max_depth, swmm_new_depth,
			                          swmm_coupling_a, swmm_coupling_s, swmm_coupling_p, exchange_q);
		});
	}

	/** @brief The backflow kernel of the driven-stage outfalls: removes each listed
	 *  outfall's requested backflow from its cell, by driven_outfall_backflow_cell.
	 *
	 *  Launched only when swmm_driven_outfalls lists a node, and only on a rank that owns
	 *  one; the default path never reaches it. One thread per outfall, and no two outfalls
	 *  share a cell (refused at startup), so no two threads write one cell. An outfall whose
	 *  requested rate is not above zero is left untouched (applied reads 0).
	 *
	 *  @param n         outfalls this rank owns
	 *  @param pos_arr   each one's flat index into the depth array
	 *  @param q_back    each one's requested backflow rate, m3/s
	 *  @param applied   on return, the rate each cell gave up, m3/s
	 */
	template<typename T>
	void compute_driven_outfall_backflow(int n, const int *pos_arr, T dx, T dt, T *h_arr, T *qx_arr, T *qy_arr,
	                                     T hextra, const T *q_back, T *applied)
	{
		#include "kokkos_utils.h"
		triton::parallel_for( AUTO_LABEL() , n , KOKKOS_LAMBDA (int k) {
			applied[k] = 0.0;
			if (q_back[k] > 0.0) {
				const int sid = pos_arr[k];
				T hij = h_arr[sid];
				T qx = qx_arr[sid];
				T qy = qy_arr[sid];
				T ap = 0.0;
				driven_outfall_backflow_cell(q_back[k], dx, dt, hextra, hij, qx, qy, ap);
				h_arr[sid] = hij;
				qx_arr[sid] = qx;
				qy_arr[sid] = qy;
				applied[k] = ap;
			}
		});
	}

}

#endif // TRITON_SWMM

#endif
