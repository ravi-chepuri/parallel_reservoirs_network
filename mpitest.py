from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"Hello from rank {rank} of {size}")


if rank == 0:
    test = 'abc'
else:
    test = None

test = comm.bcast(test, root=0)

print(f"Test {test} from rank {rank}")
