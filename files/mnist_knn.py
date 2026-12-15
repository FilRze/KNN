from keras.datasets import mnist
from matplotlib import pyplot as plt
import numpy as np
from collections import Counter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
import time


class KNN:

    def __init__(self, x_train, y_train, k):
        self.x_train = x_train
        self.y_train = y_train
        self.k = k

    def distance(self, a, b):
        return np.sqrt(sum((float(x) - float(y))**2 for x,y in zip(a.flatten(),b.flatten())))


    def find_nearest_neighbor(self, obj, current_neighbors = []):
        index = 0
        minimal_distance = self.distance(obj, self.x_train[0])
        for idx,x in enumerate(self.x_train):
            temp_distance = self.distance(obj, x)
            if temp_distance < minimal_distance and idx not in current_neighbors:
                minimal_distance = temp_distance
                index = idx
        return index

    def find_few_neighbors(self, obj):
        neighbors =[]
        for i in range(self.k):
            neighbors.append(self.find_nearest_neighbor(obj, neighbors))
        return neighbors

    def show_target(self, obj):
        neighbors = self.find_few_neighbors(obj)
        count_target = Counter(int(self.y_train[neighbor]) for neighbor in neighbors)
        return max(count_target, key=count_target.get)

    def score(self, samples , x_test, y_test):
        good_anwser = 0
        for i in range(samples):
            x_t = x_test[i]
            y_t = y_test[i]

            predict = self.show_target(x_t)

            if predict == y_t:
                good_anwser +=1

        accuracy = (good_anwser/samples)*100
        return accuracy

if __name__ == "__main__":

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    id = 0
    obj = x_test[id]
    size = 60000


    model = KNN(x_train[:size], y_train[:size], 5)
    start_time = time.perf_counter()
    result = model.show_target(obj)
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"Expected result of my knn function: {result}, Time: {elapsed_time:.4f} second")


    x_train_flat = x_train.reshape(len(x_train), 784)
    obj_flat = obj.reshape(1, 784)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(x_train_flat[:size], y_train[:size])
    start_time2 = time.perf_counter()
    result_sklearn = knn.predict(obj_flat)[0]
    end_time2 = time.perf_counter()
    elapsed_time2 = end_time2 - start_time2
    print(f"Expected result of the built knn function: {result_sklearn}, Time: {elapsed_time2:.4f} second")

    print("Correct awnser: ", y_test[id])

    samples = 10000

    x_test_flat = x_test.reshape(len(x_test), 784)
    #accuracy = model.score(samples, x_test_flat, y_test)
    accuracy2 = knn.score(x_test_flat[:samples], y_test[:samples])
    #print(f"Accuracy of my knn function: {accuracy:.2f}%")
    print(f"Accuracy of the built knn function: {accuracy2 * 100:.2f}%")

    size_plot = 60000

    x = x_train_flat[:size_plot]
    y = y_train[:size_plot]

    pca = PCA(n_components=2)
    x_2d = pca.fit_transform(x)
    obj_2d = pca.transform(obj_flat)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    scatter = ax1.scatter(x_2d[:, 0], x_2d[:, 1], c=y)
    obj_scatter = ax1.scatter(obj_2d[:, 0], obj_2d[:, 1], c="red")
    ax1.set(title = "MNIST")
    ax1.legend(scatter.legend_elements()[0] + [obj_scatter], [str(i) for i in range(10)] + ["object"],loc="lower right", title="Numbers")

    ax2.imshow(obj, cmap='gray')
    ax2.set_title(f"Label: {y_test[id]}")
    ax2.axis('off')

    plt.show()





