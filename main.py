#ALL MOVED TO JUPYTR NOTEBOOK



#imports library that uses torch, numpy, and pandas
import torch
import numpy as np
import pandas as pd
print(torch.__version__)
print(torch.backends.mps.is_available())
print(torch.backends.mps.is_built())

#creates a tensor datatype that holds ints
a = torch.tensor([0,1,2,3,4, 5])
print("Current tensor: " + str(a))

#dtype is an attribute that gives the numerical datatype of the element
#type is a method (as shown through the use of parentheses) that returns a string which represents both the data type and the backend device placement (meaning cpu or gpu)
print("dtype: " + str(a.dtype) + ", type: " + str(a.type()))

print("\nChanging tensor into float")

#changing tensor type into a float (casting)
a = a.type(torch.FloatTensor)
print("dtype: " + str(a.dtype) + ", type: " + str(a.type()))

#moving tensor to gpu (MPS)
b = a.to("mps")
print("\nMoved tensor from CPU to GPU (MPS)")
print("dtype: " + str(b.dtype) + ", type: " + str(b.type()))

#size and dimensions of the tensor
#dimension also represents the "rank" of a tensor, rank essentially means dimensions so like rank 0 is a scalar rank 1 is a vector rank 2 is a matrix and so on
print("Size: " + str(b.size()))
print("Dimensions: " + str(b.ndimension()))

print("\nChanging dimensions using the view method")

#we can convert tensors dimensions using the view method, the view method has two inputs a,b where a represents the num of rows and b represents the num of cols
#if we do not know how many values the og tensor has we can use -1 as the argument for a and pytorch will infer and pass by the length of the tensor into it
b_col = b.view(-1, 1)
print("New tensor: " + str(b_col))
print("New dimensions: " + str(b_col.ndimension()))

print("\nNumpy-torch conversion functionality: ")

#here we can see how we can convert numpy arrays into a torch tensor using the function from_numpy
numpy_arr = np.array([1.0,2.3,5.7,6.8,9.1,10.2])
torch_tensor = torch.from_numpy(numpy_arr)
print("Tensor: " + str(torch_tensor) + ", type: " + str(torch_tensor.type()))

#we can also convert a tensor back into a numpy array

again_numpy = torch_tensor.numpy()
print("Again numpy array: " + str(again_numpy))

#here we can see how to do the same thing but with pandas

print("\nPandas-torch conversion functionality: ")

pandas_series = pd.Series([0.1, 1.2, 3.1, 4.5, 8.7, 9.2])
pandasTorch = torch.from_numpy(pandas_series.values.copy())
#the copy method removes all sort of data loss error
print("Tensor: " + str(pandasTorch) + ", type: " + str(pandasTorch.type()))

#we can also convert tensors to lists

print("\nConverting tensor to list")
newTensor = torch.tensor([3,7,9,3,19,2])
tensorList = newTensor.tolist()
print("Converted list: " + str(tensorList))

#since rank 0 tensor is a scalar that means values of a 1d or Nd tensor are tensors too
#we can then get the actual value using the item method
for i in range(len(tensorList)):
    print("Tensor element at pos " + str(i) + ": " + str(newTensor[i]) + " --> " + str(newTensor[i].item()))

#to slice and select elements of a tensor and turn it into a new tensor we can create a new tensor along the specific range we want
print("\nCreating a new tensor by selecting elements of 'newTensor':")
selected = newTensor[1:6]
print(selected)

#we can also assign a range of values in a similar manner
print("\nChanging a range of values in the tensor 'selected':")
selected[0:2] = torch.tensor([1.7,2.3])
print(selected)

#operations using tensors:

print("\n\nWe are going to explore operations of tensors in torch")

#vector addition
print("\nAddition: Let's add two tensors u and v which represents vectors with componnents <1,0> and <0,1> respectively")
u = torch.tensor([1,0])
v = torch.tensor([0,1])
z = u+v
print("z = u + v --> " + str(z))

#we can also scale vectors (vector multiplication by scalar)
print("\Tensor multiplication by scalar: Let's multiply a tensor (1d vector) by a scalar. Here we have a tensor p that can be visualized in vecotr form as <2,7>, we multiply by the scalar tensor 7 and get a 1d vector result of <14,49>")
p = torch.tensor([2,7])
q = 7*p
print("7*p = " + str(q))

#now we can also define this thing called a hadamard product (you basically multiply matching indicies, the example will show better)
print("\nTensor multiplication by each other using hadamard product: Will multiply matching indicies so for <4,5>*<9,3> = <36, 15>")
u1 = torch.tensor([4,5])
v1 = torch.tensor([9,3])
z1 = u1*v1
print("u1=tensor([4,5]) * v1=tensor([9,3]) = z1 = tensor([36,15]) and here is the actual result: " + str(z1))

#now let's define the dot product
print("\nThe Dot Product: Scalar output from tensor multiplication. From linear algebra recall dot product represents in a sense how alike two vectors are (the alternate definition involving cosine shows that since multplied by cosine scalar the closer the vectors are the larger the dot product)")
z2 = torch.dot(u1,v1)
print("From above, u1 dotted with v1 equals " + str(z2.item()))

#now we define adding a constant to a tensor
print("\nAdding a constant to a tensor: Will legit just add a value to each index of the tensor, this is called broadcasting")
z3 = u1+4
print("From way above, if we add 4 to the tensor u1 we get a tensor with all indices having 4 more than before: " + str(z3))

#Now we will examine some functions that we can apply to tensors
print("We can find the max and mean of tensors using the max and mean methods respectively")
n1 = torch.tensor([1,7,15,31,72,-26,2,5])
print("Mean of the new tensor n1: " + str(n1.float().mean().item()) + ", max of the new tensor n1: " + str(n1.max().item()))