# Lesson 1: Selecting and filtering rows

## Choosing columns with SELECT

`SELECT` decides which columns appear in the result. List the columns you need, separated by commas. `SELECT *` returns every column, which is handy for exploring a table but makes real queries harder to read.

```sql
SELECT name, city FROM customers;
```

## Filtering rows with WHERE

`WHERE` keeps only the rows for which a condition is true. It is applied before the result is shown, so you can filter on a column even if you don't select it.

Comparison operators: `=`, `!=` (or `<>`), `<`, `>`, `<=`, `>=`. Text values go in single quotes: `city = 'Houston'`.

```sql
SELECT name FROM customers WHERE city = 'Houston';
```

## Combining conditions

Use `AND` when both conditions must be true and `OR` when at least one must be. `AND` is evaluated before `OR`, so use parentheses when you mix them: `WHERE (city = 'Chicago' OR city = 'Houston') AND id > 2`.

## Sorting with ORDER BY

`ORDER BY` sorts the result. The default is ascending (`ASC`, smallest first); add `DESC` for largest first. Without `ORDER BY`, the database may return rows in any order, so never rely on the order of an unsorted result.

```sql
SELECT name, price FROM products ORDER BY price DESC;
```

## Common mistakes

- Using double quotes for text values. In SQL, `'Chicago'` is a value and `"Chicago"` is usually treated as a column name.
- Forgetting that `WHERE` comes before `ORDER BY` in a query.
- Comparing with `= NULL`. Missing values are checked with `IS NULL` / `IS NOT NULL`.
