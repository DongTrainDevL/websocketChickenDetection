// realtime-server/server.js
import { createServer } from "http";
import { Server } from "socket.io";
import express from "express";

const app = express();
const httpServer = createServer(app);
const clients = {}; 

const io = new Server(httpServer, {
  cors: {
  origin: "*" },  //config All 
});

// connect to client 
io.on("connection", (socket) => {
  console.log('Conecting !');
  clients[socket.id] = { username: socket.id, room: null };
 
  // hole message from client
  socket.on("ping", (msg) => {
    console.log("client says :", msg);
    const room = clients[socket.id].room;
    if (room) {
      socket.to(room).emit("message", {
        from: `${socket.id}`,
        text: ` : ${msg}`
      });
    }
  });

  //Image send go to client 
  socket.on("sendImage", (imageData) => {
    socket.to(clients[socket.id].room).emit('receiveImage', imageData);
  });

  //server --> event back to client
  socket.on("joinRoom", (room) => {
    socket.join(room);
    clients[socket.id].room = room; 
    console.log(room, socket.id);
  });
  console.log("connected!!");
});


const PORT = 3001;
httpServer.listen(PORT, () => {
  console.log(`Socket.IO server running on http://localhost:${PORT}`);
});
