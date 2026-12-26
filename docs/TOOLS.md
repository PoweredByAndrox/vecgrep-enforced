# Tools

Every tool takes `path`: the absolute path of one index root. Queries work best in English. A **name path** joins names from the
outside in with `/`: `Update`, `Player/Update`, `engine/core/Player/Update`. A pattern matches the last parts; a leading `/` asks
for the whole path.

## Finding

| Tool | Arguments | Notes |
|---|---|---|
| `task_brief` | `task`, `glob`, `max_files` (6), `max_lines` (120) | Name every symbol and file you know; each is counted exactly and lifts the files that hold it |
| `hybrid_search` | `query`, `top_k` (8, max 20), `offset`, `alpha` (0.6), `min_score` | `alpha` 1.0 is text only, 0.0 is graph only |
| `search_code` | `query`, `top_k`, `offset`, `min_score` (0.35) | Builds the index first when there is none |
| `find_uses` | `texts` (a list), `ignore_case`, `glob`, `count`, `max_lines` (400), `offset` | A line matches when it holds any of the texts. `count=true` gives hits per file |
| `search_graph` | `query`, `limit` (20), `offset` | Words in symbol and file names |
| `graph_neighbors` | `node_id`, `depth` (1) | Callers, callees, imports, members, bases |

A paged answer says in its first or last line whether more results exist and which `offset` reads them.

## Symbols

| Tool | Arguments | Notes |
|---|---|---|
| `outline` | `file`, `depth` (1), `max_lines`, `offset` | Works without a graph |
| `find_symbol` | `name_path`, `relative_path`, `include_body`, `depth`, `substring`, `limit`, `offset` | With a file as `relative_path`, fields and enumerators are found too |
| `symbol_context` | `name_path`, `relative_path` | Body up to 150 lines, declarations, callers, callees, class members |
| `find_references` | `name_path`, `relative_path`, `max_lines`, `offset` | Each use is marked call, qualified, member or plain, with the symbol it sits in |
| `find_declaration` | `name_path`, `relative_path` | C and C++ |
| `find_implementations` | `name_path`, `relative_path` | Definitions, derived classes on every level, overrides |
| `call_path` | `source`, `target`, `max_depth` (6) | |

## Edits

All of them take `name_path` and `relative_path`, and `line` to pick one of several overloads. They keep CRLF or LF, refuse a file
that is not UTF-8, and refuse a file that changed during the call.

| Tool | Arguments | Notes |
|---|---|---|
| `replace_symbol_body` | `body` | The whole symbol, signature included. Decorators and `template <...>` lines belong to it |
| `insert_before_symbol`, `insert_after_symbol` | `body` | |
| `rename_symbol` | `new_name`, `apply` (false), `scope`, `max_lines` | Lists every site first. Comments and strings are left alone |
| `safe_delete_symbol` | | Deletes only when nothing uses the symbol, otherwise lists the uses |

A symbol that shares its first or last line with other code (`typedef struct S {} S_t;`) is refused.

## Index

| Tool | Arguments | Notes |
|---|---|---|
| `index_codebase` | `force`, `watch`, `provider` | Incremental by default |
| `index_graph` | `force` | Rebuilds by itself when the graph came from an older extractor |
| `get_index_status` | | Files, chunks, model, table sizes, live sync |
| `stop_watching` | | Ends a watcher that `watch=true` started |
| `fill_line_gaps` | `after`, `max_files` | Repairs indexes built before the lost-chunk fix. Not needed for new ones |
