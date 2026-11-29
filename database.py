import mysql.connector
import pandas as pd  


def get_connection():
    connection = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="cable_system"
    )
    return connection

def insert_records(
    i1,i2,v1,v2,irr,t1,t2,p1,p2,lof_result,svm_result
):
    connection = get_connection()
    cursor = connection.cursor()
    
    query = """
        INSERT INTO cable_table(i1,i2,v1,v2,irr,t1,t2,p1,p2,lof_result,svm_result)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """
    values = (
        i1,i2,v1,v2,irr,t1,t2,p1,p2,lof_result,svm_result
    )
    try:
        cursor.execute(query,values)
        connection.commit()
    finally:
        cursor.close()
        connection.close()
        
def get_db_records():
    connection = get_connection()
    try:
        query = """
            SELECT * 
            FROM cable_table 
            ORDER BY id DESC
        """
        return pd.read_sql(query,connection)
    finally:
        connection.close()
    