import unittest
import numpy as np
from mnist_knn import KNN

class TestKNN(unittest.TestCase):
    def setUp(self):
        self.x_train = np.array([
            [[5, 5], [5, 5]],
            [[0, 0], [0, 1]],
            [[0, 0], [0, 2]],
            [[0, 0], [0, 3]],])
        self.y_train = np.array([3, 4, 7, 7])
        self.obj = np.array([[0, 0], [1, 1]])
        self.knn = KNN(self.x_train, self.y_train, k=3)

    def test_distance(self):
        a = np.array([[8, 5], [9, 3], [8, 1]])
        b = np.array([[4, 5], [9, 3], [8, 1]])
        dist = self.knn.distance(a, b)
        self.assertEqual(dist, 4)

    def test_find_nearest_neighbor(self):
        idx = self.knn.find_nearest_neighbor(self.obj, [])
        self.assertEqual(idx, 1)

    def test_find_few_neighbors(self):
        neighbors = self.knn.find_few_neighbors(self.obj)
        self.assertEqual(neighbors, [1, 2, 3])

    def test_show_target(self):
        target = self.knn.show_target(self.obj)
        self.assertEqual(target, 7)

    def test_score(self):
        x_test = np.array([self.obj, self.obj])

        y_test_100 = np.array([7, 7])
        self.assertEqual(self.knn.score(samples=2, x_test=x_test, y_test=y_test_100), 100.0)

        y_test_50 = np.array([7, 3])
        self.assertEqual(self.knn.score(samples=2, x_test=x_test, y_test=y_test_50), 50.0)

if __name__ == "__main__":
    unittest.main()