# Database Normalization & Keys (DBMS Study Notes)

Database normalization is defined as the systematic process of organizing tables and columns in a relational database to minimize data redundancy and eliminate update anomalies.

## Core Keys
- Primary Key refers to a minimal attribute or set of attributes that uniquely identifies every row in a relation and cannot contain NULL values.
- Foreign Key is a column in one table that references the Primary Key of another table to enforce referential integrity.

## Normal Forms
- First Normal Form (1NF) requires that every table cell holds atomic, indivisible values with no repeating groups.
- Second Normal Form (2NF) ensures the table is in 1NF and every non-key attribute is fully functionally dependent on the entire primary key.
- Third Normal Form (3NF) removes transitive dependencies so non-key attributes depend only on the primary key.
- Boyce-Codd Normal Form (BCNF) strengthens 3NF by requiring that every determinant in a functional dependency is a candidate key.

## Practical Takeaway
Normalization improves data consistency and reduces storage duplication, whereas controlled denormalization is occasionally used in read-heavy analytics queries.
