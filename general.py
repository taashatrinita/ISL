class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def fire(self, inputs):
        """
        Step function activation
        """
        weighted_sum = sum(inputs[i] * self.weights[i] for i in range(len(inputs)))
        weighted_sum += self.bias

        return 1 if weighted_sum >= 0 else 0

# inputs = [1, 0, 1, 0]
# weights = [2, -1, 3, -0.5]
bias = 0.2

# n1 = Neuron(weights, bias)
# print(n1.fire(inputs))

#make a mini chatgpt here 
class NeuralNetwork:
    def __init__(self, inputs, outputs):
        self.inputs = inputs
        self.outputs = outputs

    def fire(self, inputs):
        
