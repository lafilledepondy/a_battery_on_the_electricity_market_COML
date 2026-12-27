# import torch, pyepo

# optmodel = pyepo.model.grb.shortestPathModel(grid=(5, 5)) # the CO layer (Gurobi)
# x, c = pyepo.data.shortestpath.genData(1000, 5, (5, 5), deg=4, noise_width=0.5)
# data = pyepo.data.dataset.optDataset(optmodel, x, c) # also computes y*(c) and its value
# loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True)
# model = torch.nn.Linear(5, optmodel.num_cost) # phi_w: a linear model
# spop = pyepo.func.SPOPlus(optmodel) # the SPO+ loss
# opt = torch.optim.Adam(model.parameters(), lr=1e-2)
# for epoch in range(20):
#     for x, c, y_star, obj_star in loader:
#         loss = spop(model(x), c, y_star, obj_star).mean() # one solve per sample
#         opt.zero_grad() # reset the gradients (PyTorch accumulates them)
#         loss.backward() # gradient w.r.t. w, via the subgradient of SPO+
#         opt.step() 


# TP 
# def spo_plus_loss(c_hat, costs, paths):
#     # TODO: paste the AI's code here, unchanged
#     # raise NotImplementedError("paste the AI's spo_plus_loss here")
   
#     # Solve the shortest-path problem with modified costs
#     y_hat = shortest_path(2 * c_hat - costs)

#     # Compute the SPO+ loss for each sample
#     loss = (
#         -((2 * c_hat - costs) * y_hat).sum(dim=(1, 2))
#         + (2 * c_hat * paths).sum(dim=(1, 2))
#         - (costs * paths).sum(dim=(1, 2))
#     )

#     # Return the mean loss over the batch
#     return loss.mean()
