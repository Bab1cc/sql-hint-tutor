# Lesson 3: Grouping and aggregating

## Aggregate functions

Aggregate functions turn many rows into one value: `COUNT(*)` counts rows, `SUM(x)` adds values, `AVG(x)` averages them, and `MIN(x)` / `MAX(x)` find the smallest and largest. Without `GROUP BY`, they summarize the whole table.

```sql
SELECT COUNT(*), AVG(price) FROM products;
```

## GROUP BY

`GROUP BY` splits the rows into groups that share the same values, and aggregate functions are then computed once per group. Every selected column must either be in `GROUP BY` or be inside an aggregate function.

```sql
SELECT city, COUNT(*) FROM customers GROUP BY city;
```

When grouping by something that has a name, group by its id as well (`GROUP BY c.id, c.name`), because two different customers could share a name.

## Calculations inside aggregates

You can aggregate an expression, not just a column. For example, the value of an order line is its quantity multiplied by the product's price, so the total value is `SUM(quantity * price)`. Give calculated columns a readable name with `AS`.

## Filtering groups with HAVING

`WHERE` filters rows before grouping; `HAVING` filters groups after the aggregates are computed. A condition on `COUNT(*)` or `SUM(...)` therefore belongs in `HAVING`.

```sql
SELECT city, COUNT(*) AS customers
FROM customers
GROUP BY city
HAVING COUNT(*) >= 2;
```

## Common mistakes

- Selecting a column that is neither grouped nor aggregated.
- Putting an aggregate condition in `WHERE` instead of `HAVING`.
- Counting after a join without noticing that the join duplicated rows.
