# Lesson 2: Joining tables

## Why joins are needed

Data is split across tables to avoid repeating it: an order stores only `customer_id`, and the customer's name lives once, in `customers`. A join combines rows from two tables by matching a column in one with a column in the other.

## INNER JOIN

`JOIN` (short for `INNER JOIN`) returns only the rows that have a match in both tables. The `ON` clause says which columns must be equal.

```sql
SELECT o.id, o.order_date, c.city
FROM orders o
JOIN customers c ON c.id = o.customer_id;
```

The short names `o` and `c` are table aliases. Once you have more than one table, prefix columns with an alias (`c.name`) so it is clear which table they come from, especially when both tables have a column with the same name, like `id` or `name`.

## LEFT JOIN

`LEFT JOIN` keeps every row from the left table, even when there is no match on the right. For rows without a match, the columns from the right table are `NULL`.

```sql
SELECT c.name, o.id
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id;
```

## Finding rows without a match

A common pattern is to find rows in one table that have no related rows in another, for example products that were never sold. Use a `LEFT JOIN` and keep only the rows where the right side is missing, by checking a column that can never be `NULL` in a real match (such as the right table's primary key) with `IS NULL`.

## Join conditions and duplicates

Each match produces a row. If one customer has three orders, joining customers to orders gives three rows for that customer. This is expected, but it matters when you count or sum later.

## Common mistakes

- Forgetting the `ON` condition, which pairs every row with every other row.
- Joining on the wrong columns, like `c.id = o.id` instead of `c.id = o.customer_id`.
- Writing a condition about the right table in `WHERE` after a `LEFT JOIN`, which removes the unmatched rows and turns it into an inner join.
