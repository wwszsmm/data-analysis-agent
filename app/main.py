from app.database import (
    describe_table,
    get_current_database_user,
    list_tables,
)


def main() -> None:
    current_user = get_current_database_user()
    tables = list_tables()

    print(f"Database user: {current_user}")
    print("Available tables:")

    for table_name in tables:
        print(f"- {table_name}")

    print()

    table = describe_table("pipeline_runs")

    print(f"Table: {table['table_name']}")
    print(f"Description: {table['description']}")
    print("Columns:")

    for column in table["columns"]:
        key_labels = []

        if column["primary_key"]:
            key_labels.append("PRIMARY KEY")

        if column["foreign_key"]:
            foreign_key = column["foreign_key"]
            key_labels.append(
                "FOREIGN KEY -> "
                f"{foreign_key['table']}."
                f"{foreign_key['column']}"
            )

        key_text = (
            f" [{', '.join(key_labels)}]"
            if key_labels
            else ""
        )

        print(
            f"- {column['name']}: "
            f"{column['data_type']}"
            f"{key_text}"
        )


if __name__ == "__main__":
    main()