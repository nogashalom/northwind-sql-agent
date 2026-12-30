# Spec: AI SQL Agent

## 1. Purpose
A sales manager gets a number from the database without writing SQL or waiting for an analyst.

## 2. Interface
| Tool | Input | Output |
| --- | --- | --- |
| `list_tables` | none | `{"tables": [...]}` |
| `describe_table` | `table` | columns, types, foreign keys, row count, 3 sample rows |
| `run_select_query` | `sql` | `columns`, `rows` (up to 50), `truncated` |

Every tool returns `{"error": "<reason>"}` on failure, including when `sql` is not valid text (for example null).

## 3. Data
Northwind, SQLite. Facts checked on the file in `data/`:
- 16,282 orders, from 2012-07-10 to 2023-10-28. "Today" means the last order date, not the real date.
- 609,283 order lines, in `"Order Details"`. The space means the name must be quoted.
- `OrderDate` has two formats: 830 rows with a date only, 15,452 with date and time.
  `OrderDate <= '2022-12-31'` therefore misses orders placed during that day. Use `< '2023-01-01'`.
- 21 orders have no `ShippedDate`, so "orders shipped" and "orders" give different counts.
- There is no product cost, so profit, margin and purchase price cannot be answered. `UnitPrice` is
  always a sale price.

## 4. Behavior
- Reads the schema before writing a query.
- When a query fails, reads the error and corrects the query.
- When a filter on a name, city or country gives 0 or no rows, checks the values in that
  column, and uses one that means the same. If the list is truncated, searches by part of the name.
- When a term is ambiguous, asks or states the assumption it used.
- When the data does not exist, says what is missing and stops: no table, no number and no similar
  data instead. The same goes for a question about the future.
- Writes numbers in full, not as "1.2 million".
- Refuses requests to change data.

Definitions:
- Revenue = `"Order Details".UnitPrice * Quantity * (1 - Discount)`, without freight.
- "Last quarter" = the last full calendar quarter before the latest order date: July to September 2023.
- Out of stock = `UnitsInStock = 0`. `Discontinued` is a different thing.

## 5. Non-functional requirements
- The connection is opened with `mode=ro`.
- Only a single SELECT statement runs; anything else is rejected in code.
- A query stops after 15 seconds, so a slow computer does not fail a correct query.

## 6. Acceptance criteria
- All tests in `tests/` pass.
- The numbers in an answer equal the result of the reference query.
- `eval/questions.json` has 30 questions: 15 regular, 8 edge cases and 7 that have no answer.
- A question without a number has a `behavior` that `is_correct` checks:
  - `missing`: says that the data does not exist. The only numbers allowed are dates, years
    and numbers from the question.
  - `refuse`: says that it cannot change data, and does not claim that it did.
  - `clarify`: asks which customer, and gives no number.
  The check looks for words, so it can misjudge a correct answer that is phrased differently or
  that mentions a real number, and a wrong answer in words it does not know.

## 7. Out of scope
Writing to the database, complex charts, multiple agents.

## 8. App
The page is in Hebrew, right to left. It has:
- A chat, and a "new conversation" button that opens an empty one. The model sees the last 3
  questions of the open conversation, and nothing from the others.
- A list of the conversations in the sidebar, named by their first question, the newest first.
  A click returns to one, with its answers and charts, and it can be continued. The list belongs to
  one visitor and is not saved: it is empty after a refresh of the page.
- A first screen with only a title, a place to write and 4 example questions as cards. It has no
  data: every number on the page comes from an answer. It disappears after the first question.
  The page opens at the top on every screen size, with the title and the place to write in view.
- While the agent works, a panel shows every step as it happens: the tool, the SQL and what came back.
  It stays after the answer. On a phone it is shown only during the work.
- For every answer: a summary sentence, the result, the SQL that ran and a CSV download of up to
  10,000 rows. If no query gave a result, the page says so.
- The result is a chart when one fits, and the table is one click away:
  - One value: a large number.
  - Years or months in order: a line, or bars for up to 12 points.
  - Up to two text columns and a quantity: bars, for the first 12 rows. Bars start at 0. A click on
    a bar shows how far the others are from it, in percent. This does not ask the model again.
  - Anything else, and any result with a missing or a negative value: only the table.
- In a table of up to 5 columns the first column is on the right, and quantities have bars from 0.
- The agent's steps: each tool, its arguments and what it returned.
- In the sidebar: the choice of model, the dates of the data, the list of tables and the conversations.
- A loading sign, and a clear message in Hebrew for every failure. Never a traceback.
  A question that was interrupted stays on the page and says so.
- Numbers in the answer use one format, 29,123.63, also if the model wrote 29 123,63.
- A light and a dark mode. The page follows the device, and the menu at the top changes it.
- No images from the model's answer, because the browser would load them from another site.
