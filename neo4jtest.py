from neo4j import GraphDatabase

URI = "bolt://cshtest0929.fhcxe3c4axcwhfau.japaneast.azurecontainer.io:7687"
AUTH = ("neo4j", "MyStrongPassword123!")

with GraphDatabase.driver(URI, auth=AUTH) as driver:
    driver.verify_connectivity()
    print("Connected successfully")

    with driver.session(database="neo4j") as session:
        record = session.run("RETURN 1 AS result").single()
        print(record["result"])