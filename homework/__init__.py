import pandas as pd
import pickle
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def main():
    """Entrena un modelo MLPRegressor para predecir MPG de autos."""
    
    # Cargar los datos
    dataset = pd.read_csv("files/input/auto_mpg.csv")
    
    # Limpiar datos eliminando filas con valores faltantes
    dataset = dataset.dropna()
    
    # Mapear la columna Origin a valores categóricos
    dataset["Origin"] = dataset["Origin"].map(
        {1: "USA", 2: "Europe", 3: "Japan"}
    )
    
    # Crear variables dummy para Origin
    dataset = pd.get_dummies(dataset, columns=["Origin"], prefix="", prefix_sep="")
    
    # Separar características (X) y variable objetivo (y)
    y = dataset.pop("MPG")
    X = dataset
    
    # Dividir los datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Crear y entrenar el scaler
    features_scaler = StandardScaler()
    X_train_scaled = features_scaler.fit_transform(X_train)
    X_test_scaled = features_scaler.transform(X_test)
    
    # Crear y entrenar el modelo MLPRegressor
    mlp = MLPRegressor(
        hidden_layer_sizes=(200, 100, 50),  # Tres capas ocultas con más neuronas
        activation='relu',
        solver='adam',
        alpha=0.0001,  # Menos regularización L2
        batch_size='auto',
        learning_rate='adaptive',  # Aprendizaje adaptativo
        learning_rate_init=0.001,
        max_iter=2000,  # Más iteraciones
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,  # Más paciencia
        tol=1e-6  # Tolerancia más estricta
    )
    
    # Entrenar el modelo
    mlp.fit(X_train_scaled, y_train)
    
    # Guardar el modelo y el scaler
    with open("mlp.pickle", "wb") as file:
        pickle.dump(mlp, file)
    
    with open("features_scaler.pickle", "wb") as file:
        pickle.dump(features_scaler, file)
    
    print("Modelo entrenado y guardado exitosamente!")
    print(f"Score en entrenamiento: {mlp.score(X_train_scaled, y_train):.4f}")
    print(f"Score en prueba: {mlp.score(X_test_scaled, y_test):.4f}")


if __name__ == "__main__":
    main()
